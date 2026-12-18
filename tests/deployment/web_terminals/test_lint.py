"""Tests for modules.web_terminals validation (osprey.deployment.web_terminals.lint)."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from osprey.agent_record.config import RETIRED_CONFIG_KEYS
from osprey.deployment.web_terminals import lint
from osprey.deployment.web_terminals.lint import (
    Finding,
    lint_profile_config,
    lint_web_terminals,
    profile_config_errors,
)
from osprey.deployment.web_terminals.render import TLS_LISTEN_PORT, _auth_tls_context
from osprey.docs_links import PERIMETER_LIMITS_URL
from osprey.port_layout import (
    _MAX_PORT,
    DEFAULT_PORT_BASE,
    INDEX_MAX,
    SLOTS_BY_NAME,
    default_port,
)
from osprey.services.auth_sidecar.passwords import hash_password
from osprey.utils.workspace import RETIRED_LAYER_DIRS, TIERS_DIRNAME
from osprey_connectors.types import WRITES_KEY
from tests._renders import tier_render

# A second, non-default base whose block the explicit per-family overrides
# below sit in — proves the lint reads a config override rather than assuming
# the default block, while keeping every framework port layout-derived
# instead of a retired pre-layout literal (channel_finder/okf/system_health
# are deliberately left unset, so they track whatever base a test resolves).
_OVERRIDE_PORT_BASE = 20000

_CLEAN_CONFIG = {
    "facility": {"prefix": "test"},
    "registry": {"url": "registry.example.org/demo"},
    "services": {
        "postgresql": {"port_host": 5432},
        "event_dispatcher": {"port": 8020},
        # Reaches the dispatcher over the compose network and publishes nothing
        # on the host, so it is deliberately outside the collision set.
        "dispatch_worker": {"worker_port_base": 9190, "worker_count": 1},
    },
    "modules": {
        "web_terminals": {
            "enabled": True,
            "nginx_port": default_port("nginx", base=_OVERRIDE_PORT_BASE),
            "web_base_port": default_port("web", 0, base=_OVERRIDE_PORT_BASE),
            "artifact_base_port": default_port("artifact", 0, base=_OVERRIDE_PORT_BASE),
            "ariel_base_port": default_port("ariel", 0, base=_OVERRIDE_PORT_BASE),
            "users": ["alice", "bob"],
            "default_tier": "assistant",
            "renders": {
                "assistant": tier_render("assistant", "test-assistant"),
            },
        },
    },
}


# The auth sidecar's port when `auth.port` is unset — the layout's `auth` slot at
# the base these configs resolve, derived rather than pinned to a literal so
# moving the slot moves the expectation with it.
_DEFAULT_AUTH_PORT = default_port("auth", 0, base=DEFAULT_PORT_BASE)


def _errors(findings: list[Finding]) -> list[Finding]:
    return [f for f in findings if f.severity == "error"]


def _warnings(findings: list[Finding]) -> list[Finding]:
    return [f for f in findings if f.severity == "warn"]


def test_lint_clean_config_reports_no_error_findings() -> None:
    """A well-formed, non-colliding config must produce zero error findings."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _errors(findings) == []


@pytest.mark.parametrize(
    ("users", "code"),
    [
        # Repeating a username breaks the one-service-per-user invariant.
        pytest.param(["alice", "alice"], "web_terminals.duplicate_user", id="duplicate-user"),
        # Usernames become nginx `location` keys and URL path segments — must be
        # ``^[a-z0-9][a-z0-9_-]*$``.
        pytest.param(
            ["Bad_User", "bob"], "web_terminals.invalid_username_charset", id="bad-charset"
        ),
        # Object-form users.
        # Two object-form users sharing an index would collide on every port family.
        pytest.param(
            [{"name": "alice", "index": 0}, {"name": "bob", "index": 0}],
            "web_terminals.duplicate_index",
            id="duplicate-explicit-index",
        ),
        # Object-form users must still be caught by the pre-existing duplicate-name
        # check (a dict is unhashable, so this exercises the name-based comparison).
        pytest.param(
            [{"name": "alice", "index": 0}, {"name": "alice", "index": 1}],
            "web_terminals.duplicate_user",
            id="duplicate-object-form-name",
        ),
        # A string index (e.g. from a hand-edited YAML) is not a valid port offset.
        pytest.param(
            [{"name": "alice", "index": "0"}], "web_terminals.invalid_index", id="non-integer-index"
        ),
        # `bool` is an `int` subclass in Python, but `index: true`/`false` is invalid.
        pytest.param(
            [{"name": "alice", "index": True}], "web_terminals.invalid_index", id="boolean-index"
        ),
        # Object-form entries must be held to the same charset rule as bare
        # strings — usernames still become nginx location keys either way.
        pytest.param(
            [{"name": "Bad_User", "index": 0}],
            "web_terminals.invalid_username_charset",
            id="object-form-bad-charset",
        ),
    ],
)
def test_lint_an_unusable_roster_entry_is_an_error(users: list, code: str) -> None:
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = users

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == code for f in errors)


def test_lint_port_family_overlap_with_a_deployed_service_is_an_error() -> None:
    """The web stack runs on the host netns, so a per-user family collides with
    any port a deployed service publishes."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    # artifact_base_port's band starts at index 0 above; move the event dispatcher onto
    # index 1, the port the second configured user would bind.
    config["services"]["event_dispatcher"]["port"] = default_port(
        "artifact", 1, base=_OVERRIDE_PORT_BASE
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    overlap_findings = [f for f in errors if f.code == "web_terminals.port_overlap"]
    assert overlap_findings
    assert any("artifact_base_port" in f.message for f in overlap_findings)
    assert any("services.event_dispatcher.port" in f.message for f in overlap_findings)


def test_lint_nginx_port_colliding_with_a_user_port_is_an_error() -> None:
    """nginx's listener lost its `ports.*` mirror, so it joins the collision set
    on its own — nothing else declares it any more."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    # web_base_port's index 0 — the port the first configured user binds.
    config["modules"]["web_terminals"]["nginx_port"] = default_port(
        "web", 0, base=_OVERRIDE_PORT_BASE
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    overlap_findings = [f for f in _errors(findings) if f.code == "web_terminals.port_overlap"]
    assert any("web_terminals.nginx_port" in f.message for f in overlap_findings)


def test_lint_container_internal_worker_port_is_not_in_the_collision_set() -> None:
    """A port published on no host interface cannot collide with one that is."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    # The dispatch worker's internal listener, set to a port a user also binds.
    config["services"]["dispatch_worker"]["worker_port_base"] = default_port(
        "web", 0, base=_OVERRIDE_PORT_BASE
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.port_overlap" for f in _errors(findings))


def test_lint_two_facility_owned_service_ports_colliding_is_an_error() -> None:
    """The facility band (base+900..base+999) is reserved for the facility's
    own services and no layout slot config-keys into it, so nothing exempts it
    from the general services-block collision check either: two facility
    services claiming the same port must still be caught."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    facility_port = default_port("facility", 12, base=DEFAULT_PORT_BASE)
    config["services"]["facility_archiver"] = {"port": facility_port}
    config["services"]["facility_mcp"] = {"port": facility_port}

    # Act
    findings = lint_web_terminals(config)

    # Assert
    overlap_findings = [f for f in _errors(findings) if f.code == "web_terminals.port_overlap"]
    assert any("services.facility_archiver.port" in f.message for f in overlap_findings)
    assert any("services.facility_mcp.port" in f.message for f in overlap_findings)


def test_lint_port_base_choice_can_walk_a_framework_family_onto_a_facility_service_port() -> None:
    """`port_base` moves the whole block with one knob, so choosing it
    carelessly can walk an unrelated framework family straight onto a port a
    facility service already claims for itself — the lint must catch that
    exactly as it would any other overlap."""
    # Arrange: a facility service fixed at the first port of its own band,
    # independent of `port_base`, the way a facility administrator would pick
    # it once and leave it.
    config = copy.deepcopy(_CLEAN_CONFIG)
    facility_port = default_port("facility", 0, base=DEFAULT_PORT_BASE)
    config["services"]["facility_mcp"] = {"port": facility_port}
    # channel_finder has no override in _CLEAN_CONFIG, so it tracks whatever
    # base this deployment resolves — pick a base that lands its first user
    # exactly on the facility's port.
    channel_finder_offset = SLOTS_BY_NAME["channel_finder"].offset
    config["deployment"] = {"port_base": facility_port - channel_finder_offset}

    # Act
    findings = lint_web_terminals(config)

    # Assert
    overlap_findings = [f for f in _errors(findings) if f.code == "web_terminals.port_overlap"]
    assert any("services.facility_mcp.port" in f.message for f in overlap_findings)
    assert any("channel_finder_base_port" in f.message for f in overlap_findings)


def test_lint_username_matching_a_service_name_is_not_an_error() -> None:
    """A user's compose service key is `web-<user>`, so a name like 'nginx' has
    no service key to collide with — rejecting it would be a false failure.

    Carve-out: the two names that DO collide with something a user's container
    actually holds — the audit subdirectories of the auth sidecar and of a
    dispatch worker, which are bound read-write per identity — are refused by
    `_check_reserved_audit_identities` (see the two tests below). This test is
    about compose *service keys*, which a username never becomes.
    """
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = ["nginx", "bob"]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _errors(findings) == []


@pytest.mark.parametrize("name", ["sidecar", "dispatch-worker-1"])
def test_lint_username_matching_a_service_audit_identity_is_an_error(name: str) -> None:
    """Each user's container binds `var/spool/<user>/` and `var/state/<user>/`
    read-write, so a user named after a service's identity would read and
    rewrite that service's spool and state. The render refuses it outright; this is the
    same rejection at scaffold time, before a deploy is attempted."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [name, "bob"]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert any(f.code == "web_terminals.reserved_audit_identity" for f in _errors(findings))


def test_lint_username_resembling_a_service_audit_identity_is_not_an_error() -> None:
    """The rule matches the identity exactly (`dispatch-worker-<digits>`), not
    anything that starts like one: `dispatch-worker` and `dispatch-worker-a`
    name no subdirectory any service writes."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = ["dispatch-worker", "dispatch-worker-a"]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.reserved_audit_identity" for f in findings)


def test_lint_enabled_with_empty_users_is_a_single_warning_not_an_error() -> None:
    """Zero users is valid (renders nginx + an empty landing group) but worth flagging."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = []

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _errors(findings) == []
    warnings = _warnings(findings)
    assert len(warnings) == 1
    assert warnings[0].code == "web_terminals.empty_users"


def test_lint_disabled_module_reports_nothing() -> None:
    """When web_terminals is off, none of the rules above should even run."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["enabled"] = False
    config["modules"]["web_terminals"]["users"] = ["nginx", "nginx"]  # would else double-fault

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert findings == []


def test_lint_roster_index_past_the_family_band_is_an_error() -> None:
    """A user list that can't fully resolve allocate_ports() is a consistency
    error. Every family now has a layout default, so what still fails is the
    roster outgrowing the block: a family band holds INDEX_MAX + 1 users, and
    the one past it would take the next family's port."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0},
        {"name": "bob", "index": INDEX_MAX + 1},
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.incomplete_port_families" for f in errors)
    # The finding carries the allocator's refusal, which names the user ceiling
    # and links the perimeter limits.
    message = next(f.message for f in errors if f.code == "web_terminals.incomplete_port_families")
    assert f"{INDEX_MAX + 1} users" in message
    assert PERIMETER_LIMITS_URL in message
    assert "modules.web_terminals.artifact_base_port" not in message


def test_lint_roster_filling_the_family_band_is_not_an_error() -> None:
    """The band is inclusive — a roster whose highest index is exactly INDEX_MAX
    is a full block, not an overflowing one."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0},
        {"name": "bob", "index": INDEX_MAX},
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.incomplete_port_families" for f in _errors(findings))


def test_lint_missing_base_port_is_not_an_error() -> None:
    """Every family's base port — the terminal's own `web` included — falls back
    to its layout band, so a config that names no port at all still allocates
    and must keep linting clean."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    for field in ("web_base_port", "artifact_base_port", "ariel_base_port"):
        del config["modules"]["web_terminals"][field]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.incomplete_port_families" for f in _errors(findings))


def test_lint_username_charset_rejects_leading_dash_underscore_space_and_uppercase() -> None:
    """Each of these must be rejected: leading `-`, leading `_`, an embedded space,
    and an uppercase-only name."""
    # Arrange / Act / Assert
    for bad_name in ("-x", "_x", "a b", "A"):
        config = copy.deepcopy(_CLEAN_CONFIG)
        config["modules"]["web_terminals"]["users"] = [bad_name]

        findings = lint_web_terminals(config)

        errors = _errors(findings)
        assert any(f.code == "web_terminals.invalid_username_charset" for f in errors), (
            f"expected {bad_name!r} to be rejected"
        )


def test_lint_username_charset_rejects_a_trailing_newline() -> None:
    """The charset check is a `fullmatch`, not a `match`.

    Python's `$` also matches *before* a trailing newline, so a `match` would
    report "alice\\n" as clean — a name that renders into an nginx location key
    mid-directive.
    """
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = ["alice\n"]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.invalid_username_charset" for f in errors)


def test_lint_username_charset_accepts_leading_digit() -> None:
    """A leading digit is fine — only the character class matters, not digit-first."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = ["1abc"]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.invalid_username_charset" for f in _errors(findings))


def test_lint_tls_enabled_adds_443_to_port_overlap_set() -> None:
    """When the TLS seam is enabled, port 443 (the `listen 443 ssl` port) joins the
    collision set and collides with a service already publishing 443."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["services"]["conflicting"] = {"port": 443}
    config["modules"]["web_terminals"]["tls"] = {"enabled": True}

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    overlap_findings = [f for f in errors if f.code == "web_terminals.port_overlap"]
    assert any("443" in f.message for f in overlap_findings)


def test_lint_tls_disabled_does_not_add_443_to_port_overlap_set() -> None:
    """With the TLS seam left at its default (off), 443 is just one service's
    port and must not be treated as a second, colliding source."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["services"]["conflicting"] = {"port": 443}
    # tls.enabled defaults to False; no web_terminals.tls stanza at all here.

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    overlap_findings = [f for f in errors if f.code == "web_terminals.port_overlap"]
    assert not any("443" in f.message for f in overlap_findings)


# --- index-related findings for object-form users ---------------------------
# (the duplicate, non-integer and boolean index errors are rows of
# `test_lint_an_unusable_roster_entry_is_an_error` above)


@pytest.mark.parametrize(
    "code",
    [
        # Distinct explicit indices must not falsely trigger the duplicate-index check.
        pytest.param("web_terminals.duplicate_index", id="distinct-indices"),
        # A well-formed object-form name must not trip the name-validation check.
        pytest.param("web_terminals.invalid_username_charset", id="valid-name"),
    ],
)
def test_lint_well_formed_object_form_users_report_no_roster_error(code: str) -> None:
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0},
        {"name": "bob", "index": 1},
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert not any(f.code == code for f in errors)


def test_lint_missing_index_on_object_form_user_is_an_error() -> None:
    """An object-form entry with no `index` key at all is invalid."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [{"name": "alice"}]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.invalid_index" for f in errors)


def test_lint_negative_index_is_an_error() -> None:
    """A negative index can't resolve to a real port offset."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [{"name": "alice", "index": -1}]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.invalid_index" for f in errors)


def test_lint_valid_object_form_users_report_no_index_errors() -> None:
    """A well-formed, explicit-index roster must not trip either index error check."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0},
        {"name": "bob", "index": 1},
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert not any(f.code == "web_terminals.invalid_index" for f in errors)
    assert not any(f.code == "web_terminals.duplicate_index" for f in errors)


def test_lint_non_string_display_name_is_an_error() -> None:
    """A non-string `display_name` (a config typo) is rejected — the renderer would
    otherwise drop it silently."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0, "display_name": ["not", "a", "string"]}
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.invalid_display_name" for f in errors)


def test_lint_string_display_name_reports_no_error() -> None:
    """A well-formed string `display_name` is accepted."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0, "display_name": "Operations"},
        {"name": "bob", "index": 1},  # no display_name at all is equally fine
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.invalid_display_name" for f in findings)


@pytest.mark.parametrize("method", ["token", "none", "password", "oidc"])
def test_lint_has_no_rule_about_the_retired_login_key(method: str) -> None:
    """`login:` is no longer a roster key, and lint owns no rule about it.

    Roster keys are linted one check per key rather than against a list of
    known names, so a retired key draws no finding at all — the same silence
    any other unknown key gets — and the normalizer projects it away so the
    entry deploys behind the wall. What must not survive is a code that reads
    the key: a finding that names `login: false` would be a rule that still
    believes the exemption exists."""
    # Arrange
    config = _auth_config({"method": method, "allow_insecure_http": True}, tls=False, fqdn=None)
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0, "login": True},
        {"name": "ariel", "index": 1, "login": False},
        {"name": "kiosk", "index": 2, "login": "false"},
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert [f.code for f in findings if "login" in f.code] == []
    assert not any("login: false" in f.message for f in findings)


@pytest.mark.parametrize(
    "access",
    [
        # An `access` value that is neither shorthand nor a principal list deploys
        # fail-closed as `own`, which may be the opposite of what the author believes
        # — so the typo is an ERROR rather than a silent narrowing.
        pytest.param("maybe", id="non-literal"),
        # The vocabulary is lowercase — `access: ANY` silently deploys as `own`,
        # so lint must call the spelling out.
        pytest.param("ANY", id="wrong-case"),
        # `access: true` (a plausible YAML slip for 'any') is neither shorthand nor
        # a principal list, and deploys as `own` — an ERROR, not a widened entry.
        pytest.param(True, id="boolean"),
    ],
)
def test_lint_an_unusable_user_access_is_an_error(access: object) -> None:
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [{"name": "alice", "index": 0, "access": access}]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert any(f.code == "web_terminals.invalid_user_access" for f in _errors(findings))


def test_lint_user_access_skips_non_dict_entries() -> None:
    """Bare-string (and otherwise malformed) roster entries carry no `access`
    key — the check skips them without crashing and reports nothing."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = ["alice", 42]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.invalid_user_access" for f in findings)
    assert not any(f.code == "web_terminals.user_access_inert" for f in findings)


def test_lint_access_any_without_sidecar_is_silent() -> None:
    """`access: any` under the default `auth.method: token` changes nothing —
    no sidecar stands a login wall — but it is a carried roster key, not a
    mistake: overlays concatenate the roster list, so a passive base that a
    host variant arms with `password`/`oidc` has to carry the key on the base
    entry, exactly where `oidc_subject` already sits silently."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [{"name": "alice", "index": 0, "access": "any"}]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.user_access_inert" for f in findings)


def test_lint_access_any_under_auth_none_is_silent() -> None:
    """Under `auth.method: none` the same carried-key reading holds: the open,
    tunnel-only posture is the usual passive base an `sso` variant arms."""
    # Arrange
    config = _auth_config({"method": "none"}, tls=False, fqdn=None)
    config["modules"]["web_terminals"]["users"] = [{"name": "alice", "index": 0, "access": "any"}]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.user_access_inert" for f in findings)


def test_lint_access_any_beside_the_retired_login_key_is_not_inert() -> None:
    """`login: false` used to make a shared card inert (nginx proxied the entry
    with no auth_request, so there was no identity for `access` to widen). The
    key is gone, so a shared card beside it is a plain shared card behind the
    wall, and the inert-key warning must not fire for a cause that no longer
    exists."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    web_terminals = config["modules"]["web_terminals"]
    web_terminals["auth"] = {"method": "password", "allow_insecure_http": True}
    web_terminals["users"] = [
        {"name": "alice", "index": 0, "access": "any", "login": False},
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.user_access_inert" for f in findings)


def test_lint_access_any_under_walled_auth_reports_nothing() -> None:
    """The intended use — a privileged entry in an authenticated deployment —
    is clean."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    web_terminals = config["modules"]["web_terminals"]
    web_terminals["auth"] = {"method": "password", "allow_insecure_http": True}
    web_terminals["users"] = [{"name": "alice", "index": 0, "access": "any"}]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.invalid_user_access" for f in findings)
    assert not any(f.code == "web_terminals.user_access_inert" for f in findings)


def test_lint_explicit_access_own_reports_nothing() -> None:
    """`access: own` is a valid spelling of the default — silent, even though
    the normalizer drops it."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [{"name": "alice", "index": 0, "access": "own"}]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.invalid_user_access" for f in findings)
    assert not any(f.code == "web_terminals.user_access_inert" for f in findings)


def test_lint_roster_without_access_keys_reports_no_access_findings() -> None:
    """An all-default roster (no entry declares `access`) introduces neither of
    the new finding codes."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.invalid_user_access" for f in findings)
    assert not any(f.code == "web_terminals.user_access_inert" for f in findings)


@pytest.mark.parametrize(
    "access",
    [
        ["self"],
        ["roster"],
        ["domain:example.com"],
        ["user:alice@example.com"],
        ["self", "domain:example.com"],
        # An authored ``access:`` with no value (YAML null) is the default spelled
        # out: the resolver reads it as the entry's own login, so lint stays silent.
        None,
    ],
)
def test_lint_well_formed_access_principal_lists_report_nothing(access: list[str] | None) -> None:
    """A well-formed principal list is the authored form the shorthands are
    sugar for — lint accepts every member kind the resolver does."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [{"name": "alice", "index": 0, "access": access}]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.invalid_user_access" for f in findings)


def test_lint_empty_access_list_is_an_error() -> None:
    """An empty list would admit nobody at all — not even the entry's own user —
    so it is refused with the entry named."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [{"name": "alice", "index": 0, "access": []}]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    offenders = [f for f in _errors(findings) if f.code == "web_terminals.invalid_user_access"]
    assert len(offenders) == 1
    assert "'alice'" in offenders[0].message
    assert "empty access list" in offenders[0].message


@pytest.mark.parametrize(
    ("member", "reason"),
    [
        pytest.param("team:controls", "unknown prefix", id="unknown-prefix"),
        # `group:` is the kind the vocabulary is expected to grow next, so lint
        # refuses it by name — "not supported yet" is a different instruction to
        # an operator than "unknown prefix".
        pytest.param("group:operators", "not supported yet", id="group-prefix"),
        # `user:` members that name no usable identity.
        # No identity claim holds a value with a space in it, and the member is
        # compared byte-exact — so a pasted display name never matches anybody, and
        # saying so at lint time is the only place it is caught.
        pytest.param(
            "user:alice smith@example.com",
            "no usable identity after 'user:'",
            id="user-whitespace",
        ),
        # The member is written into the deployment's compose file, where docker
        # compose substitutes `$NAME` before the sidecar reads it — so a card would
        # admit something other than what the roster says. Lint says it at author
        # time, in the resolver's own words.
        pytest.param("user:$ALICE@example.com", "'$'", id="user-dollar"),
    ],
)
def test_lint_an_unusable_access_member_is_an_error(member: str, reason: str) -> None:
    """A member outside the vocabulary, or a `user:` member naming no usable
    identity, is refused with its reason, quoting the member so the operator
    knows which line to edit."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0, "access": [member]}
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    offenders = [f for f in _errors(findings) if f.code == "web_terminals.invalid_user_access"]
    assert len(offenders) == 1
    assert f"'{member}'" in offenders[0].message
    assert reason in offenders[0].message


def test_lint_a_bare_word_naming_no_card_is_an_error() -> None:
    """A bare word is a card name; one that names no card in the roster admits
    nobody, so lint refuses it with the word quoted, as the render does."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0, "access": ["everyone"]}
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    offenders = [f for f in _errors(findings) if f.code == "web_terminals.unknown_card_member"]
    assert len(offenders) == 1
    assert "'everyone'" in offenders[0].message
    assert "no card in the roster" in offenders[0].message


def test_lint_a_bare_word_naming_a_card_is_clean() -> None:
    """A bare word that names another card admits that card's person."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0, "access": ["self", "bob"]},
        {"name": "bob", "index": 1},
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    codes = {f.code for f in _errors(findings)}
    assert "web_terminals.unknown_card_member" not in codes
    assert "web_terminals.invalid_user_access" not in codes


def test_lint_non_string_access_member_is_an_error() -> None:
    """A member that is not a string never names a principal, whatever it looks
    like in YAML."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0, "access": ["self", 42]}
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    offenders = [f for f in _errors(findings) if f.code == "web_terminals.invalid_user_access"]
    assert len(offenders) == 1
    assert "'alice'" in offenders[0].message
    assert "not a string" in offenders[0].message


def test_lint_domain_access_member_holding_an_address_is_an_error() -> None:
    """`domain:alice@example.com` reads as a grant to a domain and is a grant to
    nobody: the value is not a domain, and the member the author wanted is
    `user:`. The refusal names both readings."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0, "access": ["domain:alice@example.com"]}
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    offenders = [f for f in _errors(findings) if f.code == "web_terminals.invalid_user_access"]
    assert len(offenders) == 1
    assert "'domain:alice@example.com'" in offenders[0].message
    assert "not a bare domain" in offenders[0].message
    assert "'user:'" in offenders[0].message


def test_lint_malformed_access_reports_one_finding_per_entry() -> None:
    """Each offending entry draws its own finding, named — a roster with two
    typos does not report only the first."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0, "access": ["group:operators"]},
        {"name": "ariel", "index": 1, "access": "maybe"},
        {"name": "control", "index": 2, "access": ["domain:example.com"]},
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    offenders = [f for f in _errors(findings) if f.code == "web_terminals.invalid_user_access"]
    assert len(offenders) == 2
    assert any("'alice'" in f.message for f in offenders)
    assert any("'ariel'" in f.message for f in offenders)


def test_lint_non_string_user_theme_is_an_error() -> None:
    """A non-string `theme` (a config typo) is rejected — the renderer would
    otherwise drop it silently."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0, "theme": {"family": "desy"}}
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.invalid_user_theme" for f in errors)


def test_lint_string_user_theme_reports_no_error() -> None:
    """A well-formed string `theme` is accepted — as a family or a concrete id."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0, "theme": "desy"},
        {"name": "bob", "index": 1, "theme": "desy-light"},
        {"name": "aallezy", "index": 2},  # no theme at all is equally fine
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.invalid_user_theme" for f in findings)


def test_lint_does_not_validate_the_theme_name_itself() -> None:
    """Lint checks the TYPE, never whether the name resolves.

    The theme registry ships with the image, not with this config, and the web
    terminal already warns and falls back at startup on an unknown value. Failing
    a build over a name this module cannot authoritatively resolve would be worse
    than that warning.
    """
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0, "theme": "no-such-theme"}
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.invalid_user_theme" for f in findings)


def test_lint_non_string_user_tour_reports_error() -> None:
    """A non-string `tour` (the per-user invite policy) is an error — the
    renderer would drop it silently otherwise."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [{"name": "alice", "index": 0, "tour": False}]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.invalid_user_tour" for f in errors)


def test_lint_does_not_validate_the_tour_word_itself() -> None:
    """Lint checks the TYPE, never the vocabulary — the web terminal owns
    once/always/never and warns + falls back on an unknown value at startup."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0, "tour": "always"},
        {"name": "bob", "index": 1, "tour": "sometimes"},  # unknown word, still a string
        {"name": "aallezy", "index": 2},  # no tour at all is equally fine
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.invalid_user_tour" for f in findings)


def test_lint_bare_multi_user_list_warns_about_port_drift_risk() -> None:
    """A legacy bare list with >1 user risks positional port drift on decommission."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = ["alice", "bob"]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    warnings = _warnings(findings)
    assert any(f.code == "web_terminals.bare_list_port_drift_risk" for f in warnings)


def test_lint_bare_single_user_list_does_not_warn_about_port_drift_risk() -> None:
    """A single-user bare list has no positional drift risk to warn about."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = ["alice"]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    warnings = _warnings(findings)
    assert not any(f.code == "web_terminals.bare_list_port_drift_risk" for f in warnings)


def test_lint_explicit_index_roster_does_not_warn_about_port_drift_risk() -> None:
    """A roster already using explicit indices is exempt from the drift warning."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0},
        {"name": "bob", "index": 1},
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    warnings = _warnings(findings)
    assert not any(f.code == "web_terminals.bare_list_port_drift_risk" for f in warnings)


def test_lint_mixed_roster_does_not_crash_and_does_not_warn_about_port_drift_risk() -> None:
    """A mixed bare/object-form roster is odd but must not crash the linter, and
    is exempt from the bare-list drift warning (it isn't a pure legacy list)."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = ["alice", {"name": "bob", "index": 1}]

    # Act
    findings = lint_web_terminals(config)

    # Assert (no crash by construction; assert the drift warn specifically)
    warnings = _warnings(findings)
    assert not any(f.code == "web_terminals.bare_list_port_drift_risk" for f in warnings)


# --- render catalog identity/reference checks -------------------------------


def _tier_config(renders: dict, *, users: list, default_tier: str | None = "assistant") -> dict:
    """`_CLEAN_CONFIG` spelled the way a rendered deployment states its catalog:
    the build's `renders` projection (`kind: tier` entries), a `default_tier`,
    and roster entries that name a `tier:`."""
    config = copy.deepcopy(_CLEAN_CONFIG)
    web = config["modules"]["web_terminals"]
    del web["default_tier"]
    web["renders"] = {name: {"kind": "tier", **entry} for name, entry in renders.items()}
    if default_tier is not None:
        web["default_tier"] = default_tier
    web["users"] = users
    return config


def test_lint_clean_render_catalog_reports_no_error_findings() -> None:
    """A well-formed catalog with a valid default_tier and a matching
    explicit reference must not trip any of the new render checks."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["registry"] = {"url": "registry.example.org:5050"}
    config["modules"]["web_terminals"]["renders"] = {
        "assistant": tier_render("assistant", "als-assistant"),
        "analysis": tier_render("analysis", "als-analysis", build_profile="profiles/analysis.yml"),
    }
    config["modules"]["web_terminals"]["default_tier"] = "assistant"
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0},
        {"name": "bob", "index": 1, "tier": "analysis"},
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _errors(findings) == []


def test_lint_unknown_explicit_tier_reference_is_an_error() -> None:
    """A roster entry's own `tier:` key must name a rendered tier."""
    # Arrange
    config = _tier_config(
        {"assistant": {"project": "als-assistant"}},
        users=[{"name": "alice", "index": 0, "tier": "ghost"}],
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    unknown_ref = [f for f in errors if f.code == "web_terminals.unknown_tier_reference"]
    assert unknown_ref
    assert any("alice" in f.message and "ghost" in f.message for f in unknown_ref)
    assert any("tiers/ghost.yml" in f.message for f in unknown_ref)


def test_lint_unknown_inherited_default_tier_reference_is_an_error() -> None:
    """A user with no `tier:` of its own inherits `default_tier`; if that name
    is no rendered tier, the inherited reference is unresolvable too."""
    # Arrange
    config = _tier_config(
        {"assistant": {"project": "als-assistant"}},
        users=[{"name": "alice", "index": 0}],
        default_tier="ghost",
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.unknown_tier_reference" for f in errors)


def test_lint_default_tier_not_rendered_is_an_error() -> None:
    """`default_tier` must itself name a rendered tier."""
    # Arrange
    config = _tier_config(
        {"assistant": {"project": "als-assistant"}},
        users=[{"name": "alice", "index": 0}],
        default_tier="ghost",
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.unknown_default_tier" for f in errors)
    assert any(
        "ghost" in f.message for f in errors if f.code == "web_terminals.unknown_default_tier"
    )


def test_lint_default_tier_in_catalog_reports_no_error() -> None:
    """A `default_tier` that does name a catalog entry must not be flagged."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["renders"] = {
        "assistant": tier_render("assistant", "als-assistant"),
    }
    config["modules"]["web_terminals"]["default_tier"] = "assistant"
    config["modules"]["web_terminals"]["users"] = [{"name": "alice", "index": 0}]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert not any(f.code == "web_terminals.unknown_default_tier" for f in errors)


@pytest.mark.parametrize(
    "render_name",
    [
        # A render name becomes an image-tag suffix and a path component; it's
        # held to the same charset as usernames.
        pytest.param("Bad Render", id="bad-charset"),
        # Same `fullmatch`-not-`match` rule as the username charset check: a render
        # name with a trailing newline is not clean.
        pytest.param("ops\n", id="trailing-newline"),
    ],
)
def test_lint_render_bad_charset_is_an_error(render_name: str) -> None:
    # Arrange
    config = _tier_config(
        {render_name: {"project": "als-x"}},
        users=[{"name": "alice", "index": 0}],
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.invalid_render_charset" for f in errors)


def test_lint_render_named_after_a_service_is_not_an_error() -> None:
    """A render name becomes an image-tag suffix and a path component, never a
    compose service key, so it has no service name to collide with."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["registry"] = {"url": "registry.example.com:5050/als"}
    config["modules"]["web_terminals"]["renders"] = {
        "nginx": tier_render("nginx", "als-x"),
    }
    config["modules"]["web_terminals"]["default_tier"] = "nginx"
    config["modules"]["web_terminals"]["users"] = [{"name": "alice", "index": 0, "tier": "nginx"}]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _errors(findings) == []


def test_lint_render_seed_base_non_bool_is_an_error() -> None:
    """A render `seed_base` that isn't a boolean (e.g. the YAML string
    "false", which is truthy and would silently defeat the opt-out) is an
    error."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["renders"] = {
        "standalone": tier_render("standalone", "als-x", seed_base="false"),
    }
    config["modules"]["web_terminals"]["users"] = [{"name": "alice", "index": 0}]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.render_invalid_seed_base" for f in errors)


def test_lint_render_seed_base_bool_is_accepted() -> None:
    """A boolean `seed_base` (either value) trips no seed_base finding."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["renders"] = {
        "keep": tier_render("keep", "als-keep", seed_base=True),
        "drop": tier_render("drop", "als-drop", seed_base=False),
    }
    config["modules"]["web_terminals"]["users"] = [{"name": "alice", "index": 0}]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.render_invalid_seed_base" for f in findings)


def test_lint_render_seed_base_absent_is_accepted() -> None:
    """A render entry with no `seed_base` key at all trips no seed_base finding."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["renders"] = {
        "plain": tier_render("plain", "als-x"),
    }
    config["modules"]["web_terminals"]["users"] = [{"name": "alice", "index": 0}]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.render_invalid_seed_base" for f in findings)


def test_lint_minimal_catalog_reports_no_render_findings() -> None:
    """The minimal catalog — one default tier stating its project, no
    `tier:` keys on the roster — trips none of the per-render checks."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)

    # Act
    findings = lint_web_terminals(config)

    # Assert
    render_codes = {
        "web_terminals.invalid_render_charset",
        "web_terminals.render_invalid_seed_base",
        "web_terminals.unknown_default_tier",
        "web_terminals.unknown_tier_reference",
    }
    assert not any(f.code in render_codes for f in findings)


# --- mode-coherence checks ---------------------------------------------------


def _render_config(**overrides: object) -> dict:
    """A minimal config with a render catalog in effect, for the mode-coherence
    tests below. Callers override/add keys under `modules.web_terminals` and/or
    the top-level `registry` section via the two supported override kwargs."""
    config = copy.deepcopy(_CLEAN_CONFIG)
    web_terminals_overrides = overrides.pop("web_terminals", {})
    registry_overrides = overrides.pop("registry", None)
    assert not overrides, f"unsupported override keys: {sorted(overrides)}"
    config["modules"]["web_terminals"]["renders"] = {
        "assistant": tier_render("assistant", "als-assistant"),
    }
    config["modules"]["web_terminals"]["default_tier"] = "assistant"
    config["modules"]["web_terminals"]["users"] = [{"name": "alice", "index": 0}]
    config["modules"]["web_terminals"].update(web_terminals_overrides)
    if registry_overrides is not None:
        config["registry"] = registry_overrides
    return config


def test_lint_unknown_image_source_is_an_error() -> None:
    """An `image_source` value that is neither `registry` nor `local` is an error."""
    # Arrange
    config = _render_config(
        web_terminals={"image_source": "s3"}, registry={"url": "registry.example.org:5050"}
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.unknown_image_source" for f in errors)
    assert any("s3" in f.message for f in errors if f.code == "web_terminals.unknown_image_source")


def test_lint_registry_mode_without_registry_url_is_an_error() -> None:
    """`image_source: registry` (the default) needs registry.url to pull images."""
    # Arrange
    config = _render_config()
    del config["registry"]  # image_source unset -> registry

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.registry_mode_missing_url" for f in errors)


@pytest.mark.parametrize(
    "code",
    [
        # A registry.url that is actually set clears the coherence error.
        pytest.param("web_terminals.registry_mode_missing_url", id="registry-url-set"),
        # The default tier's image is built by the core CI job, not a
        # per-render one — it never needs `build_profile`.
        pytest.param("web_terminals.render_missing_build_profile", id="default-tier-exempt"),
    ],
)
def test_lint_registry_mode_with_registry_url_reports_no_coherence_error(code: str) -> None:
    # Arrange
    config = _render_config(registry={"url": "registry.example.org:5050"})

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert not any(f.code == code for f in errors)


def test_lint_no_render_catalog_still_requires_registry_url() -> None:
    """With no catalog every user pulls `<registry.url>/web-terminal:<tag>`, so
    the refusal is the same as with a catalog."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    del config["registry"]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    missing = [f for f in _errors(findings) if f.code == "web_terminals.registry_mode_missing_url"]
    assert len(missing) == 1
    assert "registry.url" in missing[0].message
    assert "deploy.registry.url" in missing[0].message


@pytest.mark.parametrize(
    "code",
    [
        # A no-catalog config that sets registry.url carries no coherence error.
        pytest.param("web_terminals.registry_mode_missing_url", id="no-catalog-with-registry-url"),
        # The default (unset) `image_tag` resolves to `latest`, so the empty-tag
        # check stays silent for an ordinary registry-mode config.
        pytest.param("web_terminals.empty_image_tag", id="default-image-tag"),
    ],
)
def test_lint_an_ordinary_registry_mode_config_reports_no_coherence_finding(code: str) -> None:
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == code for f in findings)


def test_lint_local_mode_with_registry_url_is_a_warning() -> None:
    """`image_source: local` never reads registry.url; setting it anyway warns."""
    # Arrange
    config = _render_config(
        web_terminals={
            "image_source": "local",
            "renders": {
                "assistant": tier_render("assistant", "als-assistant", project_path="/nonexistent"),
            },
        },
        registry={"url": "registry.example.org:5050"},
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    warnings = _warnings(findings)
    assert any(f.code == "web_terminals.local_mode_unused_registry_url" for f in warnings)


@pytest.mark.parametrize("image_source", ["registry", "local"])
def test_lint_without_catalog_is_an_error(image_source: str) -> None:
    """Web terminals need a catalog in either image source — the lint-side
    mirror of resolve_cards()'s strict ValueError guard."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    web = config["modules"]["web_terminals"]
    web["image_source"] = image_source
    del web["renders"]
    del web["default_tier"]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.requires_catalog" for f in errors)


@pytest.mark.parametrize("image_source", ["registry", "local"])
def test_lint_without_default_tier_is_an_error(image_source: str) -> None:
    """A catalog alone isn't enough; default_tier is also required."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    web = config["modules"]["web_terminals"]
    web["image_source"] = image_source
    del web["default_tier"]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.requires_catalog" for f in errors)


def test_lint_requires_catalog_fires_on_an_empty_roster() -> None:
    """The refusal does not look at the roster, exactly as the render's does."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    web = config["modules"]["web_terminals"]
    web["users"] = []
    del web["renders"]
    del web["default_tier"]

    # Act
    codes = [f.code for f in _errors(lint_web_terminals(config))]

    # Assert
    assert "web_terminals.requires_catalog" in codes


@pytest.mark.parametrize("rendered_project", [False, True])
def test_lint_ready_made_render_without_project_is_an_error(rendered_project: bool) -> None:
    """A referenced render with neither build_profile nor project names no
    directory, at either altitude."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["renders"] = {
        "assistant": tier_render(
            "assistant", None, project_path="elsewhere/assistant", build_profile=None
        ),
    }

    # Act
    findings = lint_web_terminals(config, rendered_project=rendered_project)

    # Assert
    errors = [f for f in _errors(findings) if f.code == "web_terminals.render_missing_project"]
    assert len(errors) == 1
    assert "'assistant'" in errors[0].message


@pytest.mark.parametrize("rendered_project", [False, True])
def test_lint_build_profile_render_without_project_is_not_missing_its_project(
    rendered_project: bool,
) -> None:
    """The build derives a build_profile render's project, so it is not
    reported as missing one."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["renders"] = {
        "assistant": tier_render("assistant", None, build_profile=f"{TIERS_DIRNAME}/assistant.yml"),
    }

    # Act
    findings = lint_web_terminals(config, rendered_project=rendered_project)

    # Assert
    assert not any(f.code == "web_terminals.render_missing_project" for f in findings)


def test_lint_local_mode_missing_project_path_is_an_error() -> None:
    """A referenced render with no `project_path` set can't be built locally."""
    # Arrange
    config = _render_config(
        web_terminals={
            "image_source": "local",
            "renders": {
                "assistant": tier_render("assistant", "als-assistant"),
            },
        }
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.render_missing_project_path" for f in errors)


def test_lint_local_mode_project_path_not_a_directory_is_an_error(tmp_path) -> None:
    """A `project_path` that doesn't exist (or isn't a directory) can't be built
    when the entry names no build_profile for `osprey build` to render it from."""
    # Arrange (basename matches `project` so the name invariant passes and we
    # exercise the existence check itself, not the name-mismatch check)
    missing_path = tmp_path / "als-assistant"
    config = _render_config(
        web_terminals={
            "image_source": "local",
            "renders": {
                "assistant": tier_render(
                    "assistant", "als-assistant", project_path=str(missing_path), build_profile=None
                ),
            },
        }
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.render_project_path_not_dir" for f in errors)


@pytest.mark.parametrize(
    ("present", "missing_code"),
    [
        # A project_path directory with no Dockerfile can't be built.
        pytest.param("config.yml", "render_missing_dockerfile", id="no-dockerfile"),
        # One with no config.yml can't be existence-checked for its own
        # project_name, and can't confirm the render's identity.
        pytest.param("Dockerfile", "render_missing_config_yml", id="no-config-yml"),
    ],
)
@pytest.mark.parametrize("build_profile", [False, True], ids=["unbuilt", "with-build-profile"])
def test_lint_local_mode_incomplete_project_dir_is_an_error(
    tmp_path, present: str, missing_code: str, build_profile: bool
) -> None:
    """A local-mode project_path directory missing its Dockerfile or config.yml is
    a hard error. A build_profile does NOT rescue a directory that already exists
    but is incomplete: the warning is for a render that has not happened yet, and
    a directory that is there but missing one of the two is a partial render."""
    # Arrange
    project_dir = tmp_path / "als-assistant"
    project_dir.mkdir()
    contents = {"config.yml": "project_name: als-assistant\n", "Dockerfile": "FROM scratch\n"}
    (project_dir / present).write_text(contents[present])
    extra = {"build_profile": f"{TIERS_DIRNAME}/assistant.yml"} if build_profile else {}
    config = _render_config(
        web_terminals={
            "image_source": "local",
            "renders": {
                "assistant": tier_render(
                    "assistant", "als-assistant", project_path=str(project_dir), **extra
                ),
            },
        }
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == f"web_terminals.{missing_code}" for f in errors)
    if build_profile:
        assert not any(
            f.code == "web_terminals.render_project_path_not_rendered_yet" for f in findings
        )


def test_lint_local_mode_well_formed_project_path_reports_no_error(tmp_path) -> None:
    """A project_path with a Dockerfile, a config.yml, and a matching
    project_name must not trip any of the local-mode existence checks."""
    # Arrange
    project_dir = tmp_path / "als-assistant"
    project_dir.mkdir()
    (project_dir / "Dockerfile").write_text("FROM scratch\n")
    (project_dir / "config.yml").write_text("project_name: als-assistant\n")
    config = _render_config(
        web_terminals={
            "image_source": "local",
            "renders": {
                "assistant": tier_render(
                    "assistant", "als-assistant", project_path=str(project_dir)
                ),
            },
        }
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _errors(findings) == []


def test_lint_local_mode_project_name_mismatch_is_an_error(tmp_path) -> None:
    """The catalog's `project` must equal the project_path's own config.yml
    `project_name` — a mismatch would silently mount/path against the wrong
    directory at runtime."""
    # Arrange
    project_dir = tmp_path / "als-assistant"
    project_dir.mkdir()
    (project_dir / "Dockerfile").write_text("FROM scratch\n")
    (project_dir / "config.yml").write_text("project_name: something-else\n")
    config = _render_config(
        web_terminals={
            "image_source": "local",
            "renders": {
                "assistant": tier_render(
                    "assistant", "als-assistant", project_path=str(project_dir)
                ),
            },
        }
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    mismatch = [f for f in errors if f.code == "web_terminals.render_project_mismatch"]
    assert mismatch
    assert any("als-assistant" in f.message and "something-else" in f.message for f in mismatch)


def test_lint_local_mode_unreferenced_render_project_path_is_not_checked(tmp_path) -> None:
    """A catalog entry nobody references (no user's `tier:`, not
    `default_tier`) is outside the local-mode existence checks — an unused
    draft entry never blocks a deploy since only referenced renders are ever
    built."""
    # Arrange
    project_dir = tmp_path / "als-assistant"
    project_dir.mkdir()
    (project_dir / "Dockerfile").write_text("FROM scratch\n")
    (project_dir / "config.yml").write_text("project_name: als-assistant\n")
    config = _render_config(
        web_terminals={
            "image_source": "local",
            "renders": {
                "assistant": tier_render(
                    "assistant", "als-assistant", project_path=str(project_dir)
                ),
                "unused": tier_render("unused", "draft-unused", project_path="/nonexistent"),
            },
        }
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _errors(findings) == []


# --- not-rendered-yet demotion + project-path name invariant -----------------


def test_lint_local_mode_missing_project_path_with_build_profile_is_a_warning(
    tmp_path,
) -> None:
    """A referenced render whose project_path does not exist yet but carries a
    usable build_profile is a WARNING, not an error and not a mere note.

    Not an error, because nothing is misconfigured — this is the ordinary state
    of a render added since the last build, and `osprey build` clears it. Not
    informational, because `osprey up` refuses to start until the render is
    there, so the message has to say both halves: what renders it, and that a
    start will not run meanwhile."""
    # Arrange (project_path basename matches `project`; directory not created)
    missing_path = tmp_path / "als-assistant"
    config = _render_config(
        web_terminals={
            "image_source": "local",
            "renders": {
                "assistant": tier_render(
                    "assistant",
                    "als-assistant",
                    project_path=str(missing_path),
                    build_profile=f"{TIERS_DIRNAME}/assistant.yml",
                ),
            },
        }
    )
    # A root that floors nothing, so no tier can rise above it and the unread
    # render holds no privilege the deployment does not already grant.
    config["web"] = {
        "terminal": True,
        "config_panel": {"enabled": True},
        "scaffold_gallery": {"write_enabled": True},
    }

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _errors(findings) == []
    not_rendered = [
        f
        for f in _warnings(findings)
        if f.code == "web_terminals.render_project_path_not_rendered_yet"
    ]
    assert not_rendered, findings
    # The message must name the command that renders it AND the refusal that
    # stands until then. A "osprey up will render it" promise here is the exact
    # thing that outlived the behaviour it described.
    message = not_rendered[0].message
    assert "osprey build" in message
    assert "REFUSES" in message
    assert "osprey up will render" not in message
    # The hard "not a directory" error must not fire alongside the warning.
    assert not any(f.code == "web_terminals.render_project_path_not_dir" for f in findings)


def test_lint_local_mode_missing_project_path_without_build_profile_stays_an_error(
    tmp_path,
) -> None:
    """Without a build_profile there is no delta for `osprey build` to render
    from, so a non-existent project_path remains the pre-existing hard error."""
    # Arrange
    missing_path = tmp_path / "als-assistant"
    config = _render_config(
        web_terminals={
            "image_source": "local",
            "renders": {
                "assistant": tier_render(
                    "assistant", "als-assistant", project_path=str(missing_path), build_profile=None
                ),
            },
        }
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.render_project_path_not_dir" for f in errors)
    assert not any(f.code == "web_terminals.render_project_path_not_rendered_yet" for f in findings)


def _local_mode_build_profile_config(tmp_path, build_profile: str) -> dict:
    """Local-mode config whose one render carries `build_profile`, project_path absent."""
    return _render_config(
        web_terminals={
            "image_source": "local",
            "renders": {
                "assistant": tier_render(
                    "assistant",
                    "als-assistant",
                    project_path=str(tmp_path / "als-assistant"),
                    build_profile=build_profile,
                ),
            },
        }
    )


@pytest.mark.parametrize(
    "build_profile",
    [
        "demo",  # bundled preset name -- the pre-delta spelling
        "demo",  # same, underscore spelling
        f"/abs/{TIERS_DIRNAME}/assistant.yml",  # absolute: could name any profile on the host
        f"../elsewhere/{TIERS_DIRNAME}/assistant.yml",  # climbs out of the profile
        f"{TIERS_DIRNAME}/../assistant.yml",  # climbs back out through the right directory
        "profiles/assistant.yml",  # a sibling directory of tiers/
        "assistant.yml",  # the profile root itself, not tiers/
        f"{TIERS_DIRNAME}/nested/assistant.yml",  # deeper than one level: never read as a delta
    ],
)
def test_lint_local_mode_build_profile_that_deploy_rejects_is_an_error(
    tmp_path, build_profile
) -> None:
    """`osprey up` never runs lint, so a value lint blesses and deploy
    then refuses is a gate that promised the problem away. Both sides share one
    predicate, so every shape rejected at deploy time is an ERROR here — and the
    entry is never also reported as merely awaiting a render, which it is not."""
    # Act
    findings = lint_web_terminals(_local_mode_build_profile_config(tmp_path, build_profile))

    # Assert
    errors = _errors(findings)
    bad = [f for f in errors if f.code == "web_terminals.render_build_profile_not_a_delta"]
    assert bad, f"{build_profile!r} must be an error"
    assert any(f"{TIERS_DIRNAME}/assistant.yml" in f.message for f in bad)  # names the fix
    assert not any(f.code == "web_terminals.render_project_path_not_rendered_yet" for f in findings)


@pytest.mark.parametrize(
    ("build", "expected"),
    [(tier_render, f"{TIERS_DIRNAME}/assistant.yml")],
    ids=["tier"],
)
def test_lint_not_a_delta_names_the_file_of_the_entry_kind(tmp_path, build, expected) -> None:
    """The remedy names the file `osprey init` writes for every render:
    `tiers/<name>.yml`, the login file."""
    # Arrange
    entry = build(
        "assistant",
        "als-assistant",
        project_path=str(tmp_path / "als-assistant"),
        build_profile="demo",
    )

    # Act
    findings = lint._check_one_render_project_path("assistant", entry)

    # Assert
    assert [f.code for f in findings] == ["web_terminals.render_build_profile_not_a_delta"]
    assert f"{expected!r}" in findings[0].message


def test_lint_local_mode_build_profile_shape_is_checked_even_when_rendered(tmp_path) -> None:
    """A rendered directory makes an unusable build_profile harmless only until
    someone removes it. A verdict that depended on local filesystem state would
    not be a gate, so the shape error fires for a complete render too."""
    # Arrange
    project_dir = tmp_path / "als-assistant"
    project_dir.mkdir()
    (project_dir / "Dockerfile").write_text("FROM scratch\n")
    (project_dir / "config.yml").write_text("project_name: als-assistant\n")
    config = _local_mode_build_profile_config(tmp_path, "demo")

    # Act
    errors = _errors(lint_web_terminals(config))

    # Assert
    assert any(f.code == "web_terminals.render_build_profile_not_a_delta" for f in errors)


@pytest.mark.parametrize("layer_dir", [TIERS_DIRNAME, *RETIRED_LAYER_DIRS])
def test_lint_local_mode_delta_valued_build_profile_is_accepted(tmp_path, layer_dir: str) -> None:
    """The one accepted shape -- what `osprey init` emits -- draws no
    shape finding at all. Lint cannot check the file exists (it holds a config,
    not the deployed project), and must not pretend otherwise."""
    # Act
    findings = lint_web_terminals(
        _local_mode_build_profile_config(tmp_path, f"{layer_dir}/assistant.yml")
    )

    # Assert
    assert not any(f.code == "web_terminals.render_build_profile_not_a_delta" for f in findings)
    assert any(f.code == "web_terminals.render_project_path_not_rendered_yet" for f in findings)


def test_lint_registry_mode_keeps_its_own_build_profile_vocabulary() -> None:
    """The delta rule is local-mode only. Registry mode feeds `build_profile` to
    a generated CI job as a committed profile path, so a `profiles/*.yml` value
    stays valid there and must not inherit the local-mode shape error."""
    # Arrange
    config = _render_config(
        web_terminals={
            "image_source": "registry",
            "default_tier": "assistant",
            "renders": {
                "assistant": tier_render(
                    "assistant", "als-assistant", build_profile="profiles/assistant.yml"
                ),
                "analysis": tier_render(
                    "analysis", "als-analysis", build_profile="profiles/analysis.yml"
                ),
            },
        }
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.render_build_profile_not_a_delta" for f in findings)


def test_lint_local_mode_project_path_basename_not_matching_project_is_an_error(tmp_path) -> None:
    """The render-location invariant: project_path's basename must equal the
    catalog `project`, since that basename is where `osprey build` puts the
    render. A disagreement is an error even with a build_profile present."""
    # Arrange (basename "wrong-name" != project "als-assistant"; dir absent)
    project_path = tmp_path / "wrong-name"
    config = _render_config(
        web_terminals={
            "image_source": "local",
            "renders": {
                "assistant": tier_render(
                    "assistant",
                    "als-assistant",
                    project_path=str(project_path),
                    build_profile=f"{TIERS_DIRNAME}/assistant.yml",
                ),
            },
        }
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    mismatch = [f for f in errors if f.code == "web_terminals.render_project_path_name_mismatch"]
    assert mismatch
    assert any("wrong-name" in f.message and "als-assistant" in f.message for f in mismatch)
    # The name-mismatch supersedes the awaiting-a-render demotion.
    assert not any(f.code == "web_terminals.render_project_path_not_rendered_yet" for f in findings)


def test_lint_local_mode_name_invariant_fires_for_an_otherwise_wellformed_dir(tmp_path) -> None:
    """The name invariant also fails an existing, otherwise-complete directory
    whose basename disagrees with `project`, and supersedes the inner
    Dockerfile/config.yml checks (which never run for it)."""
    # Arrange
    project_dir = tmp_path / "wrong-name"
    project_dir.mkdir()
    (project_dir / "Dockerfile").write_text("FROM scratch\n")
    (project_dir / "config.yml").write_text("project_name: als-assistant\n")
    config = _render_config(
        web_terminals={
            "image_source": "local",
            "renders": {
                "assistant": tier_render(
                    "assistant", "als-assistant", project_path=str(project_dir)
                ),
            },
        }
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.render_project_path_name_mismatch" for f in errors)
    assert not any(f.code == "web_terminals.render_missing_dockerfile" for f in errors)


def test_lint_local_mode_matching_basename_reports_no_name_invariant_error(tmp_path) -> None:
    """A project_path whose basename equals `project` must never trip the name
    invariant — the well-formed, on-disk case stays clean."""
    # Arrange
    project_dir = tmp_path / "als-assistant"
    project_dir.mkdir()
    (project_dir / "Dockerfile").write_text("FROM scratch\n")
    (project_dir / "config.yml").write_text("project_name: als-assistant\n")
    config = _render_config(
        web_terminals={
            "image_source": "local",
            "renders": {
                "assistant": tier_render(
                    "assistant", "als-assistant", project_path=str(project_dir)
                ),
            },
        }
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.render_project_path_name_mismatch" for f in findings)
    assert _errors(findings) == []


def test_lint_registry_mode_does_not_run_project_path_name_invariant(tmp_path) -> None:
    """The name invariant is a local-mode build concern; registry mode pulls
    images and must not evaluate project_path basenames at all."""
    # Arrange (basename disagrees with project, but image_source is registry)
    project_path = tmp_path / "wrong-name"
    config = _render_config(
        web_terminals={
            "renders": {
                "assistant": tier_render(
                    "assistant", "als-assistant", project_path=str(project_path)
                ),
            },
        },
        registry={"url": "registry.example.org:5050"},
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.render_project_path_name_mismatch" for f in findings)


def test_lint_two_tiers_sharing_a_project_across_renders_is_an_error() -> None:
    """Two referenced tiers with one `project` over DIFFERENT renders would
    race both builds onto the single `<project>:local` tag — the losing
    tier's users silently run the winning tier's image."""
    # Arrange
    config = _tier_config(
        {
            "assistant": {"project": "shared", "project_path": "build/shared"},
            "analysis": {"project": "shared", "project_path": "elsewhere/shared"},
        },
        users=[
            {"name": "alice", "index": 0, "tier": "assistant"},
            {"name": "bob", "index": 1, "tier": "analysis"},
        ],
    )
    config["modules"]["web_terminals"]["image_source"] = "local"

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    collisions = [f for f in errors if f.code == "web_terminals.render_project_collision"]
    assert collisions
    assert any(
        "'assistant'" in f.message and "'analysis'" in f.message and "shared:local" in f.message
        for f in collisions
    )


def test_lint_two_tiers_sharing_one_render_path_is_a_collision() -> None:
    """Every tier renders its own `build/<project>-<name>`, so two tiers naming
    one `project` collide on the `<project>:local` tag even when they also name
    one `project_path` — there is no deliberate shared render to exempt."""
    # Arrange
    config = _tier_config(
        {
            "assistant": {"project": "shared", "project_path": "build/shared"},
            "analysis": {"project": "shared", "project_path": "build/shared"},
        },
        users=[
            {"name": "alice", "index": 0, "tier": "assistant"},
            {"name": "bob", "index": 1, "tier": "analysis"},
        ],
    )
    config["modules"]["web_terminals"]["image_source"] = "local"

    # Act
    findings = lint_web_terminals(config)

    # Assert
    collisions = [
        f for f in _errors(findings) if f.code == "web_terminals.render_project_collision"
    ]
    assert len(collisions) == 1
    assert "'assistant'" in collisions[0].message and "'analysis'" in collisions[0].message


def test_lint_render_project_equal_to_deployment_project_name_is_an_error() -> None:
    """The dispatch worker already owns `<deployment project>:local`; a render
    render with the same name would overwrite it (or be overwritten) with
    entirely different content."""
    # Arrange
    config = _render_config(
        web_terminals={
            "image_source": "local",
            "renders": {
                "assistant": tier_render("assistant", "my-deploy", project_path="build/my-deploy"),
            },
        }
    )
    config["project_name"] = "my-deploy"

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    shadows = [f for f in errors if f.code == "web_terminals.render_shadows_project_image"]
    assert shadows
    assert any("my-deploy:local" in f.message for f in shadows)


def test_lint_registry_mode_skips_render_project_collision_checks() -> None:
    """Registry mode pulls per-render images; no local tags exist to collide."""
    # Arrange (both collisions present, but image_source is registry)
    config = _render_config(
        web_terminals={
            "users": [
                {"name": "alice", "index": 0, "tier": "assistant"},
                {"name": "bob", "index": 1, "tier": "analysis"},
            ],
            "renders": {
                "assistant": tier_render(
                    "assistant", "shared", build_profile="profiles/assistant.yml"
                ),
                "analysis": tier_render(
                    "analysis",
                    "shared",
                    project_path="elsewhere/shared",
                    build_profile="profiles/analysis.yml",
                ),
            },
        },
        registry={"url": "registry.example.org:5050"},
    )
    config["project_name"] = "shared"

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(
        f.code
        in (
            "web_terminals.render_project_collision",
            "web_terminals.render_shadows_project_image",
        )
        for f in findings
    )


def test_lint_registry_mode_non_default_tier_without_build_profile_is_an_error() -> None:
    """In registry mode, a non-default tier has no local project_path to
    build from — `build_profile` is its only route to a CI build job."""
    # Arrange
    config = _render_config(
        web_terminals={
            "renders": {
                "assistant": tier_render("assistant", "als-assistant"),
                "analysis": tier_render("analysis", "als-analysis", build_profile=None),
            },
            "users": [
                {"name": "alice", "index": 0},
                {"name": "bob", "index": 1, "tier": "analysis"},
            ],
        },
        registry={"url": "registry.example.org:5050"},
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    missing_profile = [f for f in errors if f.code == "web_terminals.render_missing_build_profile"]
    assert missing_profile
    assert any("analysis" in f.message for f in missing_profile)


def test_lint_registry_mode_non_default_tier_with_build_profile_reports_no_error() -> None:
    """Setting build_profile on the non-default tier clears the error."""
    # Arrange
    config = _render_config(
        web_terminals={
            "renders": {
                "assistant": tier_render("assistant", "als-assistant"),
                "analysis": tier_render(
                    "analysis", "als-analysis", build_profile="profiles/analysis.yml"
                ),
            },
            "users": [
                {"name": "alice", "index": 0},
                {"name": "bob", "index": 1, "tier": "analysis"},
            ],
        },
        registry={"url": "registry.example.org:5050"},
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert not any(f.code == "web_terminals.render_missing_build_profile" for f in errors)


# --- render extra_mounts syntax ---------------------------------------------


def test_lint_valid_render_extra_mounts_reports_no_error() -> None:
    """Well-formed compose volume strings (2 or 3 non-empty colon parts) pass."""
    # Arrange
    config = _render_config(
        web_terminals={
            "renders": {
                "assistant": tier_render(
                    "assistant",
                    "als-assistant",
                    extra_mounts=["/opt/site-data:/app/site-data:ro", "cache:/app/cache"],
                ),
            },
        },
        registry={"url": "registry.example.org:5050"},
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert not any("extra_mount" in f.code for f in errors)


def test_lint_malformed_render_extra_mount_string_is_an_error() -> None:
    """An entry that isn't a 2-or-3-part colon string renders a broken volume line."""
    # Arrange
    config = _render_config(
        web_terminals={
            "renders": {
                "assistant": tier_render(
                    "assistant",
                    "als-assistant",
                    extra_mounts=["no-colon", "/a::ro", "/a:/b:ro:extra"],
                ),
            },
        },
        registry={"url": "registry.example.org:5050"},
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = [f for f in _errors(findings) if f.code == "web_terminals.render_invalid_extra_mount"]
    assert len(errors) == 3
    assert any("no-colon" in f.message for f in errors)


def test_lint_non_list_render_extra_mounts_is_an_error() -> None:
    """`extra_mounts` must be a list; a scalar is a distinct, reported error."""
    # Arrange
    config = _render_config(
        web_terminals={
            "renders": {
                "assistant": tier_render("assistant", "als-assistant", extra_mounts="/a:/b:ro"),
            },
        },
        registry={"url": "registry.example.org:5050"},
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.render_extra_mounts_not_list" for f in errors)


def test_lint_absent_render_extra_mounts_reports_no_error() -> None:
    """A render that omits `extra_mounts` is never flagged — the key is optional."""
    # Arrange
    config = _render_config(registry={"url": "registry.example.org:5050"})

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert not any("extra_mount" in f.code for f in errors)


def test_lint_unknown_mcp_topology_is_an_error() -> None:
    """`shared_http` (and any other unrecognized value) is fail-closed at lint
    time too — the lint-side mirror of render.py's ValueError."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["mcp"] = {"topology": "shared_http"}

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.unknown_mcp_topology" for f in errors)
    assert any("shared_http" in f.message for f in errors)


def test_lint_per_container_stdio_topology_reports_no_error() -> None:
    """The one wired, default topology value must never be flagged."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["mcp"] = {"topology": "per_container_stdio"}

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert not any(f.code == "web_terminals.unknown_mcp_topology" for f in errors)


def test_lint_omitted_mcp_topology_reports_no_error() -> None:
    """No `mcp:` stanza at all (the common case) must never be flagged."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert not any(f.code == "web_terminals.unknown_mcp_topology" for f in errors)


def test_lint_empty_expanded_image_tag_is_an_error(monkeypatch) -> None:
    """A registry-mode `image_tag` referencing an unset env var expands to empty
    and is an error naming the template and the variable."""
    # Arrange
    monkeypatch.delenv("IMAGE_TAG", raising=False)
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["image_tag"] = "${IMAGE_TAG}"

    # Act
    findings = lint_web_terminals(config)

    # Assert
    [finding] = [f for f in _errors(findings) if f.code == "web_terminals.empty_image_tag"]
    assert "'${IMAGE_TAG}'" in finding.message
    assert "IMAGE_TAG is not set" in finding.message


def test_lint_a_partly_empty_image_tag_is_an_error(monkeypatch) -> None:
    """A reference that empties only part of the tag (`v${IMAGE_TAG}` gives `v`)
    would pull the wrong image, so it is an error too."""
    # Arrange
    monkeypatch.delenv("IMAGE_TAG", raising=False)
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["image_tag"] = "v${IMAGE_TAG}"

    # Act
    findings = lint_web_terminals(config)

    # Assert
    [finding] = [f for f in _errors(findings) if f.code == "web_terminals.empty_image_tag"]
    assert "resolved to 'v'" in finding.message
    assert "IMAGE_TAG is not set" in finding.message


def test_lint_empty_image_tag_in_local_mode_reports_no_warning(monkeypatch) -> None:
    """Local mode builds `:local` images and never reads `image_tag`, so an empty
    tag there is not this check's concern."""
    # Arrange
    monkeypatch.delenv("IMAGE_TAG", raising=False)
    config = copy.deepcopy(_CLEAN_CONFIG)
    web_terminals = config["modules"]["web_terminals"]
    web_terminals["image_source"] = "local"
    web_terminals["default_tier"] = "ops"
    web_terminals["renders"] = {
        "ops": tier_render("ops", "ops-app", project_path="profiles/ops"),
    }
    web_terminals["image_tag"] = "${IMAGE_TAG}"

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.empty_image_tag" for f in findings)


# --- nginx_image override -----------------------------------------------------


@pytest.mark.parametrize(
    "key",
    [
        # No `nginx_image` key (the common case) applies the render-time default and
        # must never be flagged.
        pytest.param("nginx_image", id="nginx-image"),
        # No `external_origin` key (the common case) derives the origin from
        # `deploy.fqdn` and must never be flagged.
        pytest.param("external_origin", id="external-origin"),
    ],
)
def test_lint_an_omitted_optional_key_reports_nothing(key: str) -> None:
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    assert key not in config["modules"]["web_terminals"]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(key in f.code for f in findings)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        # A non-empty string image reference is accepted silently.
        pytest.param(
            "nginx_image",
            "registry.example.com:5050/mirrors/nginx:1.31.10-alpine",
            id="nginx-image",
        ),
        # scheme://host[:port] is exactly what a browser sends as `Origin`.
        pytest.param("external_origin", "https://terminals.example.org", id="external-origin"),
    ],
)
def test_lint_a_valid_optional_string_reports_nothing(key: str, value: str) -> None:
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"][key] = value

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(key in f.code for f in findings)


def test_lint_non_string_nginx_image_is_an_error() -> None:
    """A non-string `nginx_image` cannot be an image reference — fail closed."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["nginx_image"] = 1234

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.invalid_nginx_image" for f in errors)


def test_lint_empty_nginx_image_is_a_warning() -> None:
    """An empty/whitespace-only `nginx_image` is inert (the default applies) but
    almost certainly a mistake — a non-fatal warning."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["nginx_image"] = "   "

    # Act
    findings = lint_web_terminals(config)

    # Assert
    warnings = _warnings(findings)
    assert any(f.code == "web_terminals.empty_nginx_image" for f in warnings)
    assert not any(f.code == "web_terminals.invalid_nginx_image" for f in _errors(findings))


# --- external_origin override -------------------------------------------------


@pytest.mark.parametrize(
    "external_origin",
    [
        # The quiet failure this exists to catch.
        #
        # The value is compared against the browser's `Origin` header as a whole
        # string, and no browser sends a trailing slash — so the deployment's pages
        # all load and its every write answers 403, with the only signal inside a
        # container.
        pytest.param("https://terminals.example.org/", id="trailing-slash"),
        # The origin's host is nginx's server name, where a leading `~` is a pattern.
        pytest.param("https://~terminals.example.org", id="nginx-would-read-as-a-pattern"),
        # A non-string cannot be an origin — fail closed, as render does.
        pytest.param(20000, id="non-string"),
    ],
)
def test_lint_an_unusable_external_origin_is_an_error(external_origin: object) -> None:
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["external_origin"] = external_origin

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert any(f.code == "web_terminals.invalid_external_origin" for f in _errors(findings))


def test_lint_cleartext_external_origin_under_tls_is_an_error() -> None:
    """With TLS on, the plain port redirects to the origin, so it must be https."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["tls"] = {
        "enabled": True,
        "cert": "/etc/nginx/certs/dls.crt",
        "key": "/etc/nginx/certs/dls.key",
    }
    config["modules"]["web_terminals"]["external_origin"] = "http://terminals.example.org:10000"

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert any(f.code == "web_terminals.invalid_external_origin" for f in _errors(findings))


def test_lint_empty_external_origin_is_a_warning() -> None:
    """Inert (the derivation applies) but almost certainly a mistake."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["external_origin"] = "  "

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert any(f.code == "web_terminals.empty_external_origin" for f in _warnings(findings))
    assert not any(f.code == "web_terminals.invalid_external_origin" for f in _errors(findings))


# --- auth seam checks ---------------------------------------------------------


def test_username_charset_re_is_public_for_auth_credentials() -> None:
    """`auth_credentials` imports this regex so the deploy-time charset gate and
    the lint-time check cannot drift; it is part of this module's public surface."""
    # Act / Assert
    assert lint.USERNAME_CHARSET_RE.pattern == r"^[a-z0-9][a-z0-9_-]*$"


_AUTH_CODES = frozenset(
    {
        "web_terminals.invalid_auth_stanza",
        "web_terminals.invalid_auth_method_type",
        "web_terminals.unknown_auth_method",
        "web_terminals.auth_requires_tls",
        "web_terminals.auth_insecure_http",
        "web_terminals.auth_seeded_password",
        "web_terminals.auth_oidc_missing_issuer",
        "web_terminals.auth_oidc_invalid_client_env",
        "web_terminals.auth_oidc_invalid_scopes",
        "web_terminals.auth_oidc_blank_scope",
        "web_terminals.auth_oidc_unresolvable_origin",
        "web_terminals.auth_oidc_subject_unsafe",
        "web_terminals.auth_credential_collision",
        "web_terminals.auth_credential_unevaluable",
        "web_terminals.invalid_session_lifetime",
        "web_terminals.invalid_auth_throttle",
    }
)


def _auth_config(auth: object, *, tls: bool = True, fqdn: str | None = "web.example.org") -> dict:
    """A clean config with an `auth` stanza, TLS on and an origin derivable.

    Those two defaults keep each test to the one thing it is about: with TLS
    off every auth-on config also reports the transport ERROR, and without
    `deploy.fqdn` every `oidc` config also reports the origin ERROR.
    """
    config = copy.deepcopy(_CLEAN_CONFIG)
    if fqdn is not None:
        config["deploy"] = {"fqdn": fqdn}
    web_terminals = config["modules"]["web_terminals"]
    web_terminals["auth"] = auth
    if tls:
        web_terminals["tls"] = {
            "enabled": True,
            "cert": "/etc/osprey/tls/facility.crt",
            "key": "/etc/osprey/tls/facility.key",
        }
    return config


def _auth_findings(findings: list[Finding]) -> list[Finding]:
    return [f for f in findings if f.code in _AUTH_CODES]


def test_lint_clean_password_auth_config_reports_no_auth_findings() -> None:
    """Password auth over TLS with an unambiguous roster is a valid deployment."""
    # Arrange
    config = _auth_config({"method": "password"})

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _auth_findings(findings) == []
    assert _errors(findings) == []


_UNEVALUABLE_CODE = "web_terminals.auth_credential_unevaluable"

_BROKEN_HASH = "scrypt.16384.8.1.c2FsdA"
"""A stored hash cut to five fields: provisioned, and impossible to evaluate."""


def _unevaluable(findings: list[Finding]) -> list[Finding]:
    return [f for f in findings if f.code == _UNEVALUABLE_CODE]


def _write_env_auth(root: Path, value: str) -> None:
    (root / ".env.auth").write_text(f"OSPREY_AUTH_PW_HASH_ALICE={value}\n")


def test_lint_unevaluable_stored_hash_is_a_warning(tmp_path: Path) -> None:
    """A stored hash the login service cannot read is named, never quoted."""
    # Arrange
    _write_env_auth(tmp_path, _BROKEN_HASH)
    config = _auth_config({"method": "password"})

    # Act
    findings = _unevaluable(lint_web_terminals(config, project_root=tmp_path))

    # Assert
    assert len(findings) == 1
    finding = findings[0]
    assert finding.severity == "warn"
    assert "'alice'" in finding.message
    assert "OSPREY_AUTH_PW_HASH_ALICE" in finding.message
    assert "osprey users passwd" in finding.message
    assert "c2FsdA" not in finding.message


def test_lint_minted_stored_hash_reports_nothing(tmp_path: Path) -> None:
    _write_env_auth(tmp_path, hash_password("x", n=2**4, r=1, p=1))
    config = _auth_config({"method": "password"})

    assert _unevaluable(lint_web_terminals(config, project_root=tmp_path)) == []


def test_lint_blank_stored_hash_reports_nothing(tmp_path: Path) -> None:
    """A blank entry is one `osprey up` provisions, not one it cannot read."""
    _write_env_auth(tmp_path, "")
    config = _auth_config({"method": "password"})

    assert _unevaluable(lint_web_terminals(config, project_root=tmp_path)) == []


def test_lint_missing_env_auth_reports_nothing(tmp_path: Path) -> None:
    config = _auth_config({"method": "password"})

    assert _unevaluable(lint_web_terminals(config, project_root=tmp_path)) == []


def test_lint_undecodable_env_auth_reports_nothing(tmp_path: Path) -> None:
    """An unreadable file is the deploy path's to report; the lint keeps going."""
    (tmp_path / ".env.auth").write_bytes(b"\xff\xfe")
    config = _auth_config({"method": "password"})

    assert _unevaluable(lint_web_terminals(config, project_root=tmp_path)) == []


def test_lint_stored_hash_is_not_judged_under_oidc(tmp_path: Path) -> None:
    _write_env_auth(tmp_path, _BROKEN_HASH)
    config = _auth_config(_oidc())

    assert _unevaluable(lint_web_terminals(config, project_root=tmp_path)) == []


def test_lint_stored_hash_is_not_judged_at_profile_altitude(tmp_path: Path) -> None:
    """A profile has no deployment repo, so there is no `.env.auth` to read."""
    _write_env_auth(tmp_path, _BROKEN_HASH)
    config = _auth_config({"method": "password"})

    findings = lint_web_terminals(config, rendered_project=False, project_root=tmp_path)

    assert _unevaluable(findings) == []


def test_lint_absent_auth_stanza_reports_no_auth_findings() -> None:
    """The inert default (no `auth` stanza at all) must stay silent."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _auth_findings(findings) == []


@pytest.mark.parametrize(
    "method",
    [
        # `method: none` is the explicit spelling of the default, over plain HTTP.
        pytest.param("none", id="none"),
        # `method:` with nothing after it parses to None — an omitted value, which
        # is the documented default, not a typo to reject.
        pytest.param(None, id="written-with-no-value"),
    ],
)
def test_lint_auth_method_spelling_the_default_reports_no_auth_findings(method: str | None) -> None:
    # Arrange
    config = _auth_config({"method": method}, tls=False, fqdn=None)

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _auth_findings(findings) == []


def test_lint_unknown_auth_method_is_an_error() -> None:
    """A method the sidecar cannot serve would emit an auth seam nothing answers."""
    # Arrange
    config = _auth_config({"method": "basic"})

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.unknown_auth_method" for f in errors)
    assert any("'basic'" in f.message for f in errors)


@pytest.mark.parametrize(
    ("auth", "code"),
    [
        # An empty `method` silently falls back to 'token' at render time (no login wall),
        # so lint is where an operator learns the stanza is inert.
        pytest.param({"method": ""}, "web_terminals.unknown_auth_method", id="empty-method"),
        # The issuer has no default: without it there is no IdP to redirect to.
        pytest.param(
            {"method": "oidc"}, "web_terminals.auth_oidc_missing_issuer", id="oidc-without-issuer"
        ),
    ],
)
def test_lint_an_unusable_auth_stanza_is_an_error(auth: dict, code: str) -> None:
    # Arrange
    config = _auth_config(auth)

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert any(f.code == code for f in _errors(findings))


def test_lint_non_string_auth_method_is_an_error() -> None:
    """render reads `method` defensively, so a wrong-typed one renders auth
    silently OFF — lint is the only surface that catches the type mistake."""
    # Arrange
    config = _auth_config({"method": {"password": True}})

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.invalid_auth_method_type" for f in errors)
    assert not any(f.code == "web_terminals.unknown_auth_method" for f in errors)


def test_lint_non_mapping_auth_stanza_is_an_error() -> None:
    """`auth: password` (a scalar where the mapping belongs) is read as no auth
    stanza at all — the same silent-off failure, one level up."""
    # Arrange
    config = _auth_config("password")

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert any(f.code == "web_terminals.invalid_auth_stanza" for f in _errors(findings))


def test_lint_unknown_auth_method_suppresses_downstream_auth_findings() -> None:
    """A method render cannot parse makes every method-keyed check meaningless;
    only the unknown-method ERROR is reported, not confused follow-ons."""
    # Arrange — no TLS and no fqdn, which would otherwise add two more findings
    config = _auth_config({"method": "basic"}, tls=False, fqdn=None)

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert [f.code for f in _auth_findings(findings)] == ["web_terminals.unknown_auth_method"]


@pytest.mark.parametrize("value", [-1, 0, True, "12h"])
def test_lint_unusable_session_lifetime_is_an_error(value: object) -> None:
    """render substitutes the default for anything that is not a positive whole
    number of seconds, so a shortened session silently stays long — lint is the
    only surface that catches it."""
    # Arrange
    config = _auth_config({"method": "password", "session_lifetime": value})

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = [f for f in _errors(findings) if f.code == "web_terminals.invalid_session_lifetime"]
    assert errors, [f.code for f in findings]
    assert repr(value) in errors[0].message


def test_lint_valid_session_lifetime_reports_no_auth_findings() -> None:
    """A positive whole number of seconds is exactly what render wants."""
    # Arrange
    config = _auth_config({"method": "password", "session_lifetime": 3600})

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _auth_findings(findings) == []
    assert _errors(findings) == []


def test_lint_absent_session_lifetime_reports_no_auth_findings() -> None:
    """Leaving `session_lifetime` out is the documented default, not a mistake."""
    # Arrange
    config = _auth_config({"method": "password"})

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.invalid_session_lifetime" for f in findings)
    assert _errors(findings) == []


def test_lint_empty_session_lifetime_reports_no_auth_findings() -> None:
    """`session_lifetime:` with no value loads as None — the same default, written
    out — and must not be read as a type mistake."""
    # Arrange
    config = _auth_config({"method": "password", "session_lifetime": None})

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.invalid_session_lifetime" for f in findings)
    assert _errors(findings) == []


def test_lint_auth_keys_on_a_non_mapping_auth_stanza_are_not_reported_twice() -> None:
    """A scalar `auth` has no keys to read (neither `session_lifetime` nor
    `throttle`); the stanza ERROR is the whole story."""
    # Arrange
    config = _auth_config("password")

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert [f.code for f in _auth_findings(findings)] == ["web_terminals.invalid_auth_stanza"]


@pytest.mark.parametrize(
    ("throttle", "dotted"),
    [
        ({"max_delay_s": 0.5}, "modules.web_terminals.auth.throttle.max_delay_s"),
        ({"initial_delay_s": 0}, "modules.web_terminals.auth.throttle.initial_delay_s"),
        ({"multiplier": 0.5}, "modules.web_terminals.auth.throttle.multiplier"),
        ({"forget_after_s": -1}, "modules.web_terminals.auth.throttle.forget_after_s"),
        ({"initial_delay_s": True}, "modules.web_terminals.auth.throttle.initial_delay_s"),
        ({"max_delay_s": float("inf")}, "modules.web_terminals.auth.throttle.max_delay_s"),
        ({"max_delay": 60}, "modules.web_terminals.auth.throttle.max_delay"),
        ({"max_delay": None}, "modules.web_terminals.auth.throttle.max_delay"),
        ({"max_delay_s": ""}, "modules.web_terminals.auth.throttle.max_delay_s"),
        (5, "modules.web_terminals.auth.throttle"),
    ],
)
def test_lint_unusable_auth_throttle_is_an_error(throttle: object, dotted: str) -> None:
    """render refuses the same config; lint reports it at scaffold time."""
    # Arrange
    config = _auth_config({"method": "password", "throttle": throttle})

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = [f for f in _errors(findings) if f.code == "web_terminals.invalid_auth_throttle"]
    assert errors, [f.code for f in findings]
    assert any(dotted in f.message for f in errors)


def test_lint_valid_auth_throttle_reports_no_auth_findings() -> None:
    """Four usable values are exactly what the login throttle is built from."""
    # Arrange
    config = _auth_config(
        {
            "method": "password",
            "throttle": {
                "initial_delay_s": 2,
                "multiplier": 1.5,
                "max_delay_s": 90,
                "forget_after_s": 0,
            },
        }
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _auth_findings(findings) == []
    assert _errors(findings) == []


@pytest.mark.parametrize(
    "auth",
    [
        {"method": "password"},
        {"method": "password", "throttle": None},
        {"method": "password", "throttle": {"max_delay_s": None}},
        {
            "method": "password",
            "throttle": dict.fromkeys(
                ("initial_delay_s", "multiplier", "max_delay_s", "forget_after_s")
            ),
        },
    ],
    ids=["absent", "no-value", "one-key-no-value", "every-key-no-value"],
)
def test_lint_absent_auth_throttle_reports_no_auth_findings(auth: dict) -> None:
    """Leaving `throttle` or any of its keys out, or writing it with no value, is the
    documented default."""
    # Arrange
    config = _auth_config(auth)

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.invalid_auth_throttle" for f in findings)
    assert _errors(findings) == []


def test_lint_auth_port_joins_the_port_overlap_set() -> None:
    """With auth enabled, the sidecar's listener is a real published port and
    collides with any other source claiming it."""
    # Arrange — put the sidecar on nginx's own published port
    nginx_port = default_port("nginx", base=_OVERRIDE_PORT_BASE)
    config = _auth_config({"method": "password", "port": nginx_port})

    # Act
    findings = lint_web_terminals(config)

    # Assert
    overlap_findings = [f for f in _errors(findings) if f.code == "web_terminals.port_overlap"]
    assert any("web_terminals.auth.port" in f.message for f in overlap_findings)
    assert any(str(nginx_port) in f.message for f in overlap_findings)


def test_lint_default_auth_port_joins_the_port_overlap_set() -> None:
    """The sidecar's layout default is claimed just as an explicit port is."""
    # Arrange
    config = _auth_config({"method": "password"})
    config["services"] = {"conflicting": {"port": _DEFAULT_AUTH_PORT}}

    # Act
    findings = lint_web_terminals(config)

    # Assert
    overlap_findings = [f for f in _errors(findings) if f.code == "web_terminals.port_overlap"]
    assert any("web_terminals.auth.port" in f.message for f in overlap_findings)


def test_lint_auth_port_absent_from_overlap_set_when_method_is_none() -> None:
    """No sidecar is rendered for `method: none`, so its port must not be
    reserved against an ordinary config that happens to claim it."""
    # Arrange
    config = _auth_config({"method": "none", "port": _DEFAULT_AUTH_PORT}, tls=False, fqdn=None)
    config["services"] = {"conflicting": {"port": _DEFAULT_AUTH_PORT}}

    # Act
    findings = lint_web_terminals(config)

    # Assert
    overlap_findings = [f for f in _errors(findings) if f.code == "web_terminals.port_overlap"]
    assert not any("web_terminals.auth.port" in f.message for f in overlap_findings)


# --- tls.port / auth.port: the listener-port range rule and the collision set -


def _tls_config(tls: dict[str, object]) -> dict:
    """A clean config with an enabled `tls` stanza carrying the given keys."""
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["deploy"] = {"fqdn": "web.example.org"}
    config["modules"]["web_terminals"]["tls"] = {
        "enabled": True,
        "cert": "/etc/osprey/tls/facility.crt",
        "key": "/etc/osprey/tls/facility.key",
        **tls,
    }
    return config


def _listener_port_findings(findings: list[Finding]) -> list[Finding]:
    return [f for f in _errors(findings) if f.code == "web_terminals.invalid_listener_port"]


#: The whole domain `render._port_int` substitutes a default for: a negative,
#: zero, a `bool` (which passes `isinstance(..., int)`), a port written as a
#: string, and one past the top of the TCP range. Spelled once because the two
#: listener keys are held to ONE rule — a shape added to only one of the two
#: lists would leave the other key's silent fallback unreported.
_UNUSABLE_PORTS = [-1, 0, True, "8443", _MAX_PORT + 1]


@pytest.mark.parametrize("value", _UNUSABLE_PORTS)
def test_lint_unusable_tls_port_is_an_error(value: object) -> None:
    """render substitutes 443 for anything that is not a real TCP port, so a
    deployment that meant to move its listener silently stays on 443."""
    # Arrange
    config = _tls_config({"port": value})

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _listener_port_findings(findings)
    assert errors, [f.code for f in findings]
    assert "modules.web_terminals.tls.port" in errors[0].message
    assert repr(value) in errors[0].message
    assert str(TLS_LISTEN_PORT) in errors[0].message


@pytest.mark.parametrize("value", _UNUSABLE_PORTS)
def test_lint_unusable_auth_port_is_an_error(value: object) -> None:
    """The same rule covers the sidecar's listener, whose silent fallback is the
    port layout's `auth` slot rather than 443."""
    # Arrange
    config = _auth_config({"method": "password", "port": value})

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _listener_port_findings(findings)
    assert errors, [f.code for f in findings]
    assert "modules.web_terminals.auth.port" in errors[0].message
    assert repr(value) in errors[0].message
    assert str(_DEFAULT_AUTH_PORT) in errors[0].message


def test_lint_valid_listener_ports_report_no_findings() -> None:
    """A rootless deployment on unprivileged ports is exactly what the keys are
    for, and must lint clean."""
    # Arrange
    config = _tls_config({"port": 8443})
    config["modules"]["web_terminals"]["auth"] = {"method": "password", "port": 8444}

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _errors(findings) == []


@pytest.mark.parametrize("spelling", [{}, {"port": None}], ids=["absent", "empty"])
def test_lint_unset_listener_ports_report_no_findings(spelling: dict[str, object]) -> None:
    """An absent key, and a `port:` written with no value, are the documented
    defaults rather than type mistakes."""
    # Arrange
    config = _tls_config(spelling)
    config["modules"]["web_terminals"]["auth"] = {"method": "password", **spelling}

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _listener_port_findings(findings) == []
    assert _errors(findings) == []


def test_lint_tls_port_collides_with_the_plain_listener() -> None:
    """nginx cannot bind its HTTP listener and its TLS listener to one port; the
    collision names `tls.port` rather than a literal 443."""
    # Arrange
    nginx_port = default_port("nginx", base=_OVERRIDE_PORT_BASE)
    config = _tls_config({"port": nginx_port})

    # Act
    findings = lint_web_terminals(config)

    # Assert
    overlap_findings = [f for f in _errors(findings) if f.code == "web_terminals.port_overlap"]
    assert any("web_terminals.tls.port" in f.message for f in overlap_findings)
    assert any("web_terminals.nginx_port" in f.message for f in overlap_findings)


def test_lint_tls_port_collides_with_the_auth_sidecar_port() -> None:
    """Both listeners in the same seam, both published on the host: putting them
    on one port is a collision reported by both names."""
    # Arrange
    config = _tls_config({"port": _DEFAULT_AUTH_PORT})
    config["modules"]["web_terminals"]["auth"] = {"method": "password"}

    # Act
    findings = lint_web_terminals(config)

    # Assert
    overlap_findings = [f for f in _errors(findings) if f.code == "web_terminals.port_overlap"]
    assert any("web_terminals.tls.port" in f.message for f in overlap_findings)
    assert any("web_terminals.auth.port" in f.message for f in overlap_findings)


def test_lint_tls_port_joins_the_overlap_set_when_the_auth_method_is_unknown() -> None:
    """`_auth_context` degrades to None for a method render cannot parse, but
    nginx still binds the TLS listener — so the entry is read off the raw stanza
    and survives."""
    # Arrange
    config = _tls_config({"port": 8443})
    config["modules"]["web_terminals"]["auth"] = {"method": "basic"}
    config["services"]["conflicting"] = {"port": 8443}

    # Act
    findings = lint_web_terminals(config)

    # Assert
    overlap_findings = [f for f in _errors(findings) if f.code == "web_terminals.port_overlap"]
    assert any("web_terminals.tls.port" in f.message for f in overlap_findings)
    assert any("services.conflicting.port" in f.message for f in overlap_findings)


def test_lint_unusable_tls_port_reserves_the_port_render_falls_back_to() -> None:
    """The collision entry is resolved the way render resolves it, so a value
    nginx would never listen on reserves 443 rather than itself."""
    # Arrange
    config = _tls_config({"port": _MAX_PORT + 1})
    config["services"]["conflicting"] = {"port": TLS_LISTEN_PORT}

    # Act
    findings = lint_web_terminals(config)

    # Assert
    overlap_findings = [f for f in _errors(findings) if f.code == "web_terminals.port_overlap"]
    assert any(f"Port {TLS_LISTEN_PORT} " in f.message for f in overlap_findings)
    assert any("web_terminals.tls.port" in f.message for f in overlap_findings)


@pytest.mark.parametrize("enabled", [True, False, None, 1, 0, "yes", ""])
def test_lint_reserves_the_tls_port_exactly_when_render_reads_tls_as_enabled(
    enabled: object,
) -> None:
    """The collision set and the render agree about what `tls.enabled` means,
    truthy non-bools included."""
    # Arrange
    config = _tls_config({"port": 8443})
    config["modules"]["web_terminals"]["tls"]["enabled"] = enabled
    config["services"]["conflicting"] = {"port": 8443}

    # Act
    findings = lint_web_terminals(config)

    # Assert
    overlap_findings = [f for f in _errors(findings) if f.code == "web_terminals.port_overlap"]
    reserved = any("web_terminals.tls.port" in f.message for f in overlap_findings)
    assert reserved is _auth_tls_context(config["modules"]["web_terminals"])["tls_enabled"]


def test_lint_auth_without_tls_is_an_error() -> None:
    """Session cookies over cleartext HTTP is refused at render time; lint says
    so at scaffold time."""
    # Arrange
    config = _auth_config({"method": "password"}, tls=False)

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.auth_requires_tls" for f in errors)
    assert not any(f.code == "web_terminals.auth_insecure_http" for f in _warnings(findings))


def test_lint_auth_without_tls_and_allow_insecure_http_is_a_warning() -> None:
    """The escape hatch makes the config renderable — the risk is restated as a
    warning at every lint, not silently accepted once."""
    # Arrange
    config = _auth_config({"method": "password", "allow_insecure_http": True}, tls=False)

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert any(f.code == "web_terminals.auth_insecure_http" for f in _warnings(findings))
    assert not any(f.code == "web_terminals.auth_requires_tls" for f in _errors(findings))


@pytest.mark.parametrize("fqdn", ["127.0.0.1", "localhost", "LOCALHOST"])
def test_lint_auth_insecure_http_warning_is_withheld_on_loopback(fqdn: str) -> None:
    """With the origin browsers use naming loopback the deployment is
    same-host-only, so its cookies cross no network path — the exact case the
    escape hatch exists for (and the demo preset's demo posture).
    A real hostname brings the warning back with the exposure."""
    # Arrange
    config = _auth_config({"method": "password", "allow_insecure_http": True}, tls=False, fqdn=fqdn)

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.auth_insecure_http" for f in _warnings(findings))
    assert not any(f.code == "web_terminals.auth_requires_tls" for f in _errors(findings))


def test_lint_auth_insecure_http_warns_for_a_loopback_fqdn_behind_a_real_http_origin() -> None:
    """Browsers log in at `external_origin`, so a loopback `deploy.fqdn` behind a
    plain-HTTP origin on a real host still sends the cookie over the network."""
    # Arrange
    config = _auth_config(
        {"method": "password", "allow_insecure_http": True}, tls=False, fqdn="127.0.0.1"
    )
    config["modules"]["web_terminals"]["external_origin"] = "http://ops.example.org:8080"

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert any(f.code == "web_terminals.auth_insecure_http" for f in _warnings(findings))


def test_lint_auth_insecure_http_is_withheld_behind_an_https_external_origin() -> None:
    """An `https` origin in front of a plain-HTTP nginx is the topology the escape
    hatch is documented for: the browser's leg is carried over TLS."""
    # Arrange
    config = _auth_config(
        {"method": "password", "allow_insecure_http": True}, tls=False, fqdn="ops.example.org"
    )
    config["modules"]["web_terminals"]["external_origin"] = "https://ops.example.org"

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.auth_insecure_http" for f in _warnings(findings))
    assert not any(f.code == "web_terminals.auth_requires_tls" for f in _errors(findings))


def test_lint_auth_insecure_http_still_warns_when_the_origin_cannot_be_derived() -> None:
    """An origin that cannot be derived is never read as loopback."""
    # Arrange
    config = _auth_config({"method": "password", "allow_insecure_http": True}, tls=False, fqdn=None)

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert any(f.code == "web_terminals.auth_insecure_http" for f in _warnings(findings))


_SEEDED_CODE = "web_terminals.auth_seeded_password"


def _seeded_config(tmp_path: Path, *, fqdn: str | None, **auth: object) -> dict:
    """Password auth whose roster publishes alice's password in `profile.yml`."""
    (tmp_path / "profile.yml").write_text(
        "name: demo\n"
        "config:\n"
        "  modules.web_terminals:\n"
        "    users:\n"
        "      - {name: alice, index: 0, password: demo-pw-alice}\n"
    )
    return _auth_config({"method": "password", **auth}, fqdn=fqdn)


def _seeded(findings: list[Finding]) -> list[Finding]:
    return [f for f in findings if f.code == _SEEDED_CODE]


def test_lint_seeded_password_on_a_networked_origin_is_an_error(tmp_path: Path) -> None:
    """A published password on a host browsers reach from elsewhere is an open login."""
    # Arrange
    config = _seeded_config(tmp_path, fqdn="ops.example.org")

    # Act
    findings = _seeded(lint_web_terminals(config, project_root=tmp_path))

    # Assert
    assert [f.severity for f in findings] == ["error"]
    message = findings[0].message
    assert "'alice'" in message
    assert "osprey users passwd alice" in message
    assert "https://ops.example.org" in message
    assert "demo-pw-alice" not in message


def test_lint_seeded_password_is_an_error_over_tls_too(tmp_path: Path) -> None:
    """TLS stops sniffing; it does not make a published password secret."""
    # Arrange
    config = _seeded_config(tmp_path, fqdn="ops.example.org")
    assert config["modules"]["web_terminals"]["tls"]["enabled"] is True

    # Act
    findings = _seeded(lint_web_terminals(config, project_root=tmp_path))

    # Assert
    assert len(findings) == 1


@pytest.mark.parametrize("fqdn", ["127.0.0.1", "localhost"])
def test_lint_seeded_password_on_a_loopback_origin_reports_nothing(
    tmp_path: Path, fqdn: str
) -> None:
    """The demo on this machine keeps its demo logins."""
    # Arrange
    config = _seeded_config(tmp_path, fqdn=fqdn)

    # Act
    findings = _seeded(lint_web_terminals(config, project_root=tmp_path))

    # Assert
    assert findings == []


def test_lint_seeded_password_behind_a_real_external_origin_is_an_error(tmp_path: Path) -> None:
    """Browsers log in at `external_origin`, whatever `deploy.fqdn` says."""
    # Arrange
    config = _seeded_config(tmp_path, fqdn="127.0.0.1")
    config["modules"]["web_terminals"]["external_origin"] = "https://ops.example.org"

    # Act
    findings = _seeded(lint_web_terminals(config, project_root=tmp_path))

    # Assert
    assert len(findings) == 1
    assert "https://ops.example.org" in findings[0].message


def test_lint_seeded_password_when_the_origin_cannot_be_derived_is_an_error(
    tmp_path: Path,
) -> None:
    """An origin nobody can name is not read as loopback."""
    # Arrange
    config = _seeded_config(tmp_path, fqdn=None)

    # Act
    findings = _seeded(lint_web_terminals(config, project_root=tmp_path))

    # Assert
    assert len(findings) == 1
    assert "cannot be derived" in findings[0].message


def test_lint_rotated_password_reports_nothing(tmp_path: Path) -> None:
    """A stored hash of a chosen password refuses the published one."""
    # Arrange
    config = _seeded_config(tmp_path, fqdn="ops.example.org")
    (tmp_path / ".env.auth").write_text(f"OSPREY_AUTH_PW_HASH_ALICE={hash_password('chosen')}\n")

    # Act
    findings = _seeded(lint_web_terminals(config, project_root=tmp_path))

    # Assert
    assert findings == []


def test_lint_seeded_shared_card_names_the_hash_retirement(tmp_path: Path) -> None:
    """A shared card's password cannot be changed, so its remedy retires the stored hash."""
    # Arrange
    config = _seeded_config(tmp_path, fqdn="ops.example.org")
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0},
        {"name": "ops", "index": 1, "access": "any"},
    ]
    (tmp_path / "profile.yml").write_text(
        "name: demo\n"
        "config:\n"
        "  modules.web_terminals:\n"
        "    users:\n"
        "      - {name: alice, index: 0, password: demo-pw-alice}\n"
        "      - {name: ops, index: 1, access: any, password: demo-pw-ops}\n"
    )
    (tmp_path / ".env.auth").write_text(f"OSPREY_AUTH_PW_HASH_OPS={hash_password('demo-pw-ops')}\n")

    # Act
    findings = _seeded(lint_web_terminals(config, project_root=tmp_path))

    # Assert
    assert len(findings) == 1
    message = findings[0].message
    assert (
        "Run `osprey users passwd alice` and delete `OSPREY_AUTH_PW_HASH_OPS` from "
        "`.env.auth`, then run `osprey up`"
    ) in message
    assert "decommission" not in message
    assert "demo-pw-ops" not in message


@pytest.mark.parametrize("method", ["token", "none", "oidc"])
def test_lint_seeded_password_is_only_checked_under_password_auth(
    tmp_path: Path, method: str
) -> None:
    """Only password auth has an OSPREY-held password to accept."""
    # Arrange
    _seeded_config(tmp_path, fqdn="ops.example.org")
    auth = _oidc() if method == "oidc" else {"method": method}
    config = _auth_config(auth, fqdn="ops.example.org")

    # Act
    findings = _seeded(lint_web_terminals(config, project_root=tmp_path))

    # Assert
    assert findings == []


def test_lint_seeded_password_is_not_checked_at_profile_altitude(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A profile has no `.env` or `.env.auth` of a deployment to read yet."""
    # Arrange
    config = _seeded_config(tmp_path, fqdn="ops.example.org")
    monkeypatch.chdir(tmp_path)
    dotted = {
        "deploy.fqdn": config["deploy"]["fqdn"],
        "modules.web_terminals": config["modules"]["web_terminals"],
    }

    # Act
    findings = _seeded(lint_profile_config(dotted))

    # Assert
    assert findings == []


def test_lint_auth_with_tls_reports_no_transport_finding() -> None:
    """With TLS on, `allow_insecure_http` is inert and nothing is reported."""
    # Arrange
    config = _auth_config({"method": "password", "allow_insecure_http": True})

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.auth_insecure_http" for f in _warnings(findings))
    assert not any(f.code == "web_terminals.auth_requires_tls" for f in _errors(findings))


def test_lint_auth_method_none_without_tls_reports_no_transport_finding() -> None:
    """Plain HTTP is only a finding once there is a session cookie to protect."""
    # Arrange
    config = _auth_config({"method": "none"}, tls=False, fqdn=None)

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.auth_requires_tls" for f in _errors(findings))


def test_lint_clean_oidc_auth_config_reports_no_auth_findings() -> None:
    """A complete OIDC stanza over TLS with a derivable origin is valid."""
    # Arrange
    config = _auth_config(
        {
            "method": "oidc",
            "oidc": {
                "issuer": "https://idp.example.org/realms/osprey",
                "client_id_env": "FACILITY_OIDC_CLIENT_ID",
                "client_secret_env": "FACILITY_OIDC_CLIENT_SECRET",
            },
        }
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _auth_findings(findings) == []


def test_lint_auth_oidc_with_empty_issuer_is_an_error() -> None:
    """An empty issuer is as unusable as an absent one."""
    # Arrange
    config = _auth_config({"method": "oidc", "oidc": {"issuer": ""}})

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert any(f.code == "web_terminals.auth_oidc_missing_issuer" for f in _errors(findings))


@pytest.mark.parametrize(
    "code",
    [
        # Both env-var names carry a documented OSPREY_AUTH_OIDC_* default, so
        # omitting them is a valid config, not a missing field.
        pytest.param("web_terminals.auth_oidc_invalid_client_env", id="client-env-names"),
        # The sidecar ships `openid profile email`, so omitting the key is valid.
        pytest.param("web_terminals.auth_oidc_invalid_scopes", id="scopes"),
    ],
)
def test_lint_auth_oidc_omitted_optional_keys_report_no_error(code: str) -> None:
    # Arrange
    config = _auth_config({"method": "oidc", "oidc": {"issuer": "https://idp.example.org"}})

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == code for f in _errors(findings))


def test_lint_auth_oidc_empty_client_id_env_is_an_error() -> None:
    """An unusable name silently restores the default variable, which this
    deployment has not set — the sidecar would read an unset credential."""
    # Arrange
    config = _auth_config(
        {"method": "oidc", "oidc": {"issuer": "https://idp.example.org", "client_id_env": "  "}}
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.auth_oidc_invalid_client_env" for f in errors)
    assert any("client_id_env" in f.message for f in errors)


def test_lint_auth_oidc_non_string_client_secret_env_is_an_error() -> None:
    """The field names an environment variable; a non-string is the same silent
    fallback as an empty one."""
    # Arrange
    config = _auth_config(
        {
            "method": "oidc",
            "oidc": {"issuer": "https://idp.example.org", "client_secret_env": ["A", "B"]},
        }
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.auth_oidc_invalid_client_env" for f in errors)
    assert any("client_secret_env" in f.message for f in errors)


@pytest.mark.parametrize(
    "scopes",
    [["openid", 3], {"openid": True}, [], "   ", 7],
    ids=["list-with-a-non-string", "mapping", "empty-list", "blank-string", "number"],
)
def test_lint_auth_oidc_unreadable_scopes_are_an_error(scopes: object) -> None:
    """Render emits no scopes line for these, so what was authored never ships."""
    # Arrange
    config = _auth_config(
        {"method": "oidc", "oidc": {"issuer": "https://idp.example.org", "scopes": scopes}}
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    assert any(f.code == "web_terminals.auth_oidc_invalid_scopes" for f in errors)
    assert any("auth.oidc.scopes" in f.message for f in errors)


def test_lint_auth_oidc_blank_scope_entry_is_an_error() -> None:
    """One slip, reported once, with the entry named.

    A blank entry has no legitimate reading, so the finding points at the index
    rather than restating the whole list as unreadable.
    """
    # Arrange
    config = _auth_config(
        {
            "method": "oidc",
            "oidc": {"issuer": "https://idp.example.org", "scopes": ["openid", "  "]},
        }
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _auth_findings(_errors(findings))
    assert [f.code for f in errors] == ["web_terminals.auth_oidc_blank_scope"]
    assert "modules.web_terminals.auth.oidc.scopes[1]" in errors[0].message


@pytest.mark.parametrize(
    "scopes",
    [["openid", "profile"], "openid profile", ["openid"]],
    ids=["list", "joined-string", "one-scope"],
)
def test_lint_auth_oidc_readable_scopes_report_no_error(scopes: object) -> None:
    """Both authored shapes reach the sidecar, so neither is a finding."""
    # Arrange
    config = _auth_config(
        {"method": "oidc", "oidc": {"issuer": "https://idp.example.org", "scopes": scopes}}
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.auth_oidc_invalid_scopes" for f in _errors(findings))


def test_lint_auth_oidc_without_deploy_fqdn_is_an_error() -> None:
    """The redirect_uri is built from the deployment's external origin; without
    `deploy.fqdn` there is no origin, so no login can complete."""
    # Arrange
    config = _auth_config(
        {"method": "oidc", "oidc": {"issuer": "https://idp.example.org"}}, fqdn=None
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert any(f.code == "web_terminals.auth_oidc_unresolvable_origin" for f in _errors(findings))


def test_lint_auth_password_mode_without_deploy_fqdn_reports_no_origin_error() -> None:
    """Only the OIDC callback needs an absolute origin; password mode's flow is
    same-origin and relative throughout."""
    # Arrange
    config = _auth_config({"method": "password"}, fqdn=None)

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(
        f.code == "web_terminals.auth_oidc_unresolvable_origin" for f in _errors(findings)
    )


def test_lint_auth_password_mode_reports_no_oidc_findings() -> None:
    """The whole OIDC block is unread in password mode."""
    # Arrange
    config = _auth_config({"method": "password"})

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code.startswith("web_terminals.auth_oidc") for f in findings)


def test_lint_auth_oidc_subject_with_dollar_is_an_error() -> None:
    """A ``$`` in ``oidc_subject`` is mangled by compose-document interpolation.

    The subject travels through the compose *document* (an ``environment:``
    entry), not an env_file, so the deploy-time ``$`` scan over the env files
    never sees it — the interpolated value silently maps the user to an
    identity the IdP never issues, and that one user can never log in.
    """
    # Arrange
    config = _auth_config(
        {"method": "oidc", "oidc": {"issuer": "https://idp.example.org"}},
    )
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "oidc_subject": "user$123@example.org"},
        {"name": "bob", "oidc_subject": "bob@example.org"},
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    offenders = [f for f in errors if f.code == "web_terminals.auth_oidc_subject_unsafe"]
    assert len(offenders) == 1
    assert "'alice'" in offenders[0].message
    assert "bob" not in offenders[0].message


def test_lint_auth_oidc_clean_subjects_report_no_subject_finding() -> None:
    """UUIDs and emails — the common subject shapes — pass untouched."""
    # Arrange
    config = _auth_config(
        {"method": "oidc", "oidc": {"issuer": "https://idp.example.org"}},
    )
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "oidc_subject": "8f14e45f-ceea-4a5c-9c76-01dd8f7f56a2"},
        {"name": "bob", "oidc_subject": "bob@example.org"},
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.auth_oidc_subject_unsafe" for f in findings)


def test_lint_auth_oidc_subject_check_is_mode_gated() -> None:
    """A leftover subject from an earlier oidc posture is unread in password
    mode — the template emits no OIDC settings there, so there is nothing to
    mangle and nothing to flag."""
    # Arrange
    config = _auth_config({"method": "password"})
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "oidc_subject": "user$123@example.org"},
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.auth_oidc_subject_unsafe" for f in findings)


def test_lint_auth_credential_collision_is_an_error() -> None:
    """`alice-b` and `alice_b` normalize onto one OSPREY_AUTH_PW_HASH_ALICE_B
    entry — one operator's password would open the other's terminal."""
    # Arrange
    config = _auth_config({"method": "password"})
    config["modules"]["web_terminals"]["users"] = ["alice-b", "alice_b"]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    errors = _errors(findings)
    collisions = [f for f in errors if f.code == "web_terminals.auth_credential_collision"]
    assert collisions
    assert "OSPREY_AUTH_PW_HASH_ALICE_B" in collisions[0].message
    assert "'alice-b'" in collisions[0].message and "'alice_b'" in collisions[0].message


def test_lint_auth_credential_collision_covers_object_form_users() -> None:
    """The roster's object form keys credentials exactly as the bare form does."""
    # Arrange
    config = _auth_config({"method": "password"})
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice-b", "index": 0},
        {"name": "alice_b", "index": 1},
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert any(f.code == "web_terminals.auth_credential_collision" for f in _errors(findings))


def test_lint_distinct_usernames_report_no_auth_credential_collision() -> None:
    """A roster whose names map onto distinct suffixes is unambiguous."""
    # Arrange
    config = _auth_config({"method": "password"})

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.auth_credential_collision" for f in _errors(findings))


def test_lint_auth_credential_collision_not_reported_in_oidc_mode() -> None:
    """OIDC deployments hold no per-user credential variable to collide on."""
    # Arrange
    config = _auth_config({"method": "oidc", "oidc": {"issuer": "https://idp.example.org"}})
    config["modules"]["web_terminals"]["users"] = ["alice-b", "alice_b"]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.auth_credential_collision" for f in _errors(findings))


def test_lint_auth_credential_collision_not_reported_when_auth_is_off() -> None:
    """No auth means no credential file; the roster keys nothing."""
    # Arrange
    config = _auth_config({"method": "none"}, tls=False, fqdn=None)
    config["modules"]["web_terminals"]["users"] = ["alice-b", "alice_b"]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.auth_credential_collision" for f in _errors(findings))


def test_lint_duplicate_subject_with_a_shared_card_is_an_error() -> None:
    """One person holding two cards (same subject, one per role) is fine on an
    owner-only roster — but with a shared card present the sidecar must resolve
    every login to a single entry, so the duplicate becomes a refused login
    (`ambiguous_identity`) and lint says so while the fix is still cheap.
    Stripped-exact comparison: surrounding whitespace does not hide a match."""
    # Arrange
    config = _auth_config({"method": "oidc", "oidc": {"issuer": "https://idp.example.org"}})
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0, "oidc_subject": "thorsten@example.org"},
        {"name": "alice-admin", "index": 1, "oidc_subject": " thorsten@example.org "},
        {"name": "control", "index": 2, "access": "any"},
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    offenders = [
        f for f in _errors(findings) if f.code == "web_terminals.shared_card_duplicate_subject"
    ]
    assert len(offenders) == 1
    assert "alice" in offenders[0].message
    assert "alice-admin" in offenders[0].message
    assert "control" not in offenders[0].message
    assert "ambiguous_identity" in offenders[0].message
    assert "one of them only" in offenders[0].message


def test_lint_duplicate_email_subjects_differing_only_in_case_are_an_error() -> None:
    """Under ``claim: email`` the sidecar matches a mailbox without regard to
    case, so two entries spelling one address in two cases are the same
    ambiguity a byte-identical pair is — and lint sees it the way the
    callback would."""
    # Arrange
    config = _auth_config(
        {"method": "oidc", "oidc": {"issuer": "https://idp.example.org", "claim": "email"}}
    )
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0, "oidc_subject": "Alice@example.com"},
        {"name": "alice-admin", "index": 1, "oidc_subject": "alice@example.com"},
        {"name": "control", "index": 2, "access": "any"},
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    offenders = [
        f for f in _errors(findings) if f.code == "web_terminals.shared_card_duplicate_subject"
    ]
    assert len(offenders) == 1
    assert "alice" in offenders[0].message
    assert "alice-admin" in offenders[0].message


@pytest.mark.parametrize(
    ("second_name", "first_subject", "second_subject"),
    [
        # The default ``sub`` claim is case-sensitive at the sidecar, so the
        # same two spellings are two identities there — and two here.
        pytest.param(
            "alice-admin", "IDP|Thorsten", "idp|thorsten", id="sub-differing-only-in-case"
        ),
        # A shared card alone is not the finding — every subject mapping to one
        # entry resolves unambiguously.
        pytest.param("bob", "thorsten@example.org", "bob@example.org", id="distinct-subjects"),
    ],
)
def test_lint_distinct_subjects_on_a_shared_card_are_not_a_duplicate_subject(
    second_name: str, first_subject: str, second_subject: str
) -> None:
    # Arrange
    config = _auth_config({"method": "oidc", "oidc": {"issuer": "https://idp.example.org"}})
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0, "oidc_subject": first_subject},
        {"name": second_name, "index": 1, "oidc_subject": second_subject},
        {"name": "control", "index": 2, "access": "any"},
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.shared_card_duplicate_subject" for f in findings)


def test_lint_duplicate_subject_without_a_shared_card_reports_nothing() -> None:
    """The same two-cards-one-person roster with no shared entry is silent:
    every login still arrives through the card that was clicked, so nothing
    is ambiguous — the documented behaviour change, pinned from both sides."""
    # Arrange
    config = _auth_config({"method": "oidc", "oidc": {"issuer": "https://idp.example.org"}})
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0, "oidc_subject": "thorsten@example.org"},
        {"name": "alice-admin", "index": 1, "oidc_subject": "thorsten@example.org"},
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.shared_card_duplicate_subject" for f in findings)


def test_lint_shared_card_with_a_subject_is_a_warning() -> None:
    """`access: any` beside a non-empty `oidc_subject`, under `oidc`: a shared
    card is opened with the OPENER's identity, so the card's own subject only
    lets that one identity open it as itself. The hazard is the other
    reading — `access: any` typo'd onto a personal card, which hands the
    terminal to every mapped roster identity the moment `oidc` is in force —
    so the finding names the entry and both ways out."""
    # Arrange
    config = _auth_config({"method": "oidc", "oidc": {"issuer": "https://idp.example.org"}})
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0, "access": "any", "oidc_subject": "thorsten@example.org"},
        {"name": "bob", "index": 1, "oidc_subject": "bob@example.org"},
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    offenders = [f for f in _warnings(findings) if f.code == "web_terminals.shared_card_subject"]
    assert len(offenders) == 1
    assert "'alice'" in offenders[0].message
    assert "'bob'" not in offenders[0].message
    assert "thorsten@example.org" not in offenders[0].message
    # The authored value, quoted as written — the sugar form reaches this rule
    # through the same predicate every list-valued card does.
    assert "sets access 'any'" in offenders[0].message
    assert "narrow it to access: own" in offenders[0].message
    assert "oidc_subject" in offenders[0].message


def test_lint_shared_card_with_a_blank_subject_reports_nothing() -> None:
    """An empty or whitespace-only `oidc_subject` maps no identity — there is
    nothing on the card for the finding to be about."""
    # Arrange
    config = _auth_config({"method": "oidc", "oidc": {"issuer": "https://idp.example.org"}})
    config["modules"]["web_terminals"]["users"] = [
        {"name": "control", "index": 0, "access": "any", "oidc_subject": "  "},
        {"name": "bob", "index": 1, "oidc_subject": "bob@example.org"},
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.shared_card_subject" for f in findings)


def test_lint_shared_card_subject_check_is_mode_gated() -> None:
    """Only `oidc` reads the subject mapping. On a passive `none` base that an
    `oidc` variant arms, both keys are carried base-entry state (see the
    `access: any` carried-key tests above); the finding belongs to the merged
    render where the wall stands, not to every build of the base."""
    # Arrange
    config = _auth_config({"method": "none"}, tls=False, fqdn=None)
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0, "access": "any", "oidc_subject": "thorsten@example.org"},
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.shared_card_subject" for f in findings)


def test_lint_duplicate_subject_check_is_mode_gated() -> None:
    """Password mode reads no subject mapping at all — leftover subjects from
    an earlier oidc posture cannot collide."""
    # Arrange
    config = _auth_config({"method": "password"})
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0, "oidc_subject": "thorsten@example.org"},
        {"name": "alice-admin", "index": 1, "oidc_subject": "thorsten@example.org"},
        {"name": "control", "index": 2, "access": "any"},
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert not any(f.code == "web_terminals.shared_card_duplicate_subject" for f in findings)


def _oidc(**oidc_overrides: object) -> dict:
    """An `auth` stanza in `oidc` mode, with the issuer every such config needs."""
    oidc: dict = {"issuer": "https://idp.example.org"}
    oidc.update(oidc_overrides)
    return {"method": "oidc", "oidc": oidc}


def _principal_config(
    auth: object, access: object, *, tls: bool = True, fqdn: str | None = "web.example.org"
) -> dict:
    """A roster whose third card carries `access`, under the given auth stanza."""
    config = _auth_config(auth, tls=tls, fqdn=fqdn)
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0},
        {"name": "bob", "index": 1},
        {"name": "logbook", "index": 2, "access": access},
    ]
    return config


def _coded(findings: list[Finding], code: str) -> list[Finding]:
    return [f for f in findings if f.code == f"web_terminals.{code}"]


def test_lint_user_principal_under_password_is_an_error() -> None:
    """A password login asserts no claims, so an identity named by one is an
    identity nothing in this deployment can produce — the card does not admit
    the person it was written for, and nothing else says so."""
    # Arrange
    config = _principal_config({"method": "password"}, ["user:alice@example.com"])

    # Act
    findings = lint_web_terminals(config)

    # Assert
    offenders = _coded(_errors(findings), "access_principal_without_idp")
    assert len(offenders) == 1
    assert "'logbook'" in offenders[0].message
    assert "'user:alice@example.com'" in offenders[0].message
    assert "auth.method: oidc" in offenders[0].message


def test_lint_domain_principal_under_password_is_an_error() -> None:
    """`domain:` is named by the same absent claim as `user:`, one finding each."""
    # Arrange
    config = _principal_config(
        {"method": "password"}, ["domain:example.com", "user:alice@example.com"]
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    offenders = _coded(_errors(findings), "access_principal_without_idp")
    assert len(offenders) == 2
    reported = " ".join(finding.message for finding in offenders)
    assert "'domain:example.com'" in reported
    assert "'user:alice@example.com'" in reported


def test_lint_roster_shorthands_under_password_report_nothing() -> None:
    """`own`, `any` and an unwritten key name no identity-provider principal;
    password deployments have used all three since before the vocabulary."""
    # Arrange
    config = _auth_config({"method": "password"})
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0, "access": "own"},
        {"name": "bob", "index": 1},
        {"name": "logbook", "index": 2, "access": "any"},
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _coded(findings, "access_principal_without_idp") == []


@pytest.mark.parametrize(
    ("claim", "members", "code"),
    [
        # The rule is about the method that asserts no claims; oidc asserts them.
        pytest.param(
            "email",
            ["user:alice@example.com"],
            "access_principal_without_idp",
            id="principal-under-oidc",
        ),
        # The one claim that carries a domain — the shape this feature exists for.
        pytest.param(
            "email",
            ["domain:example.com"],
            "access_domain_without_email_claim",
            id="domain-with-the-email-claim",
        ),
        # `user:` names the value of whatever claim the deployment maps on, so an
        # opaque one is exactly what it is for.
        pytest.param(
            "sub",
            ["user:8a41-ff02"],
            "access_domain_without_email_claim",
            id="user-needs-no-email-claim",
        ),
    ],
)
def test_lint_access_principal_under_oidc_reports_nothing(
    claim: str, members: list[str], code: str
) -> None:
    # Arrange
    config = _principal_config(_oidc(claim=claim), members)

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _coded(findings, code) == []


def test_lint_access_principal_without_a_wall_reports_nothing() -> None:
    """A passive base stands no wall, and profile overlays concatenate the
    roster rather than merging it by name — so the base entry has to carry the
    `access` key the armed host variant needs. Reporting it here would fire on
    every build of a config that is correct for the variant that uses it."""
    # Arrange
    config = _principal_config(
        {"method": "none"}, ["user:alice@example.com", "domain:example.com"], tls=False, fqdn=None
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _coded(findings, "access_principal_without_idp") == []
    assert _coded(findings, "access_domain_without_email_claim") == []
    assert _coded(findings, "duplicate_access_principal") == []


def test_lint_unreadable_access_reports_only_the_parser_refusal() -> None:
    """`group:` is refused by the single parser, with the sentence that says it
    is reserved. These rules stay quiet rather than burying it."""
    # Arrange
    config = _principal_config({"method": "password"}, ["group:operators"])

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert len(_coded(_errors(findings), "invalid_user_access")) == 1
    assert _coded(findings, "access_principal_without_idp") == []


def test_lint_domain_principal_without_an_email_claim_is_an_error() -> None:
    """No deployment sets `auth.oidc.claim`, and the sidecar's fallback carries
    no domain — so an unset claim is the common way a `[domain:]` card admits
    nobody, with a green build and a login page that comes up."""
    # Arrange
    config = _principal_config(_oidc(), ["domain:example.com"])

    # Act
    findings = lint_web_terminals(config)

    # Assert
    offenders = _coded(_errors(findings), "access_domain_without_email_claim")
    assert len(offenders) == 1
    assert "'logbook'" in offenders[0].message
    assert "'domain:example.com'" in offenders[0].message
    assert "auth.oidc.claim is not set, so it resolves to the opaque 'sub'" in (
        offenders[0].message
    )
    assert "auth.oidc.claim: email" in offenders[0].message


def test_lint_domain_principal_with_an_opaque_claim_is_an_error() -> None:
    """A claim that is set but holds an opaque identifier fails the same way,
    and the message names the claim the deployment configured."""
    # Arrange
    config = _principal_config(_oidc(claim="sub"), ["domain:example.com"])

    # Act
    findings = lint_web_terminals(config)

    # Assert
    offenders = _coded(_errors(findings), "access_domain_without_email_claim")
    assert len(offenders) == 1
    assert "auth.oidc.claim is 'sub'" in offenders[0].message


def test_lint_domain_claim_check_is_mode_gated() -> None:
    """Under `password` the member is already reported once, by the rule that
    says no claim arrives at all; saying it twice buries both."""
    # Arrange
    config = _principal_config({"method": "password"}, ["domain:example.com"])

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _coded(findings, "access_domain_without_email_claim") == []
    assert len(_coded(_errors(findings), "access_principal_without_idp")) == 1


def test_lint_user_principals_differing_only_in_case_are_an_error() -> None:
    """Under an `email` claim the sidecar compares mailboxes without regard to
    case, so these two are one identity: removing the line the operator
    recognises leaves the card open to the one they did not see."""
    # Arrange
    config = _principal_config(
        _oidc(claim="email"), ["user:Alice@example.com", "user:alice@example.com"]
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    offenders = _coded(_errors(findings), "duplicate_access_principal")
    assert len(offenders) == 1
    assert "'logbook'" in offenders[0].message
    assert "user:Alice@example.com" in offenders[0].message
    assert "user:alice@example.com" in offenders[0].message
    assert "'email' claim" in offenders[0].message


@pytest.mark.parametrize(
    "members",
    [
        # An exact repeat is a duplicate under every claim, opaque ones included.
        pytest.param(["user:8a41-ff02", "user:8a41-ff02"], id="user"),
        # A literal repeat, and under a claim that folds nothing: the domain fold
        # is the resolver's, not the claim's, so it holds for every deployment.
        pytest.param(["domain:example.com", "domain:example.com"], id="domain"),
    ],
)
def test_lint_repeated_principal_is_an_error(members: list[str]) -> None:
    # Arrange
    config = _principal_config(_oidc(claim="sub"), members)

    # Act
    findings = lint_web_terminals(config)

    # Assert
    offenders = _coded(_errors(findings), "duplicate_access_principal")
    assert len(offenders) == 1
    assert "the same member more than once" in offenders[0].message


@pytest.mark.parametrize(
    ("claim", "members"),
    [
        # Outside an `email` claim the value is opaque and compared byte-exact, so
        # two cases of one string are two identities an identity provider may well
        # keep distinct — the resolver leaves `user:` byte-exact for that reason.
        pytest.param("sub", ["user:8A41-FF02", "user:8a41-ff02"], id="case-under-opaque-claim"),
        # The shape this rule must never touch: a card admitting two people.
        pytest.param(
            "email", ["user:alice@example.com", "user:bob@example.com"], id="distinct-users"
        ),
        # Two facilities on one card is the shape this rule must never touch.
        pytest.param("email", ["domain:example.com", "domain:example.net"], id="distinct-domains"),
    ],
)
def test_lint_distinct_principals_report_no_duplicate(claim: str, members: list[str]) -> None:
    # Arrange
    config = _principal_config(_oidc(claim=claim), members)

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _coded(findings, "duplicate_access_principal") == []


def test_lint_duplicate_principals_are_scoped_to_one_card() -> None:
    """Two cards admitting one person is a roster, not a duplicate."""
    # Arrange
    config = _auth_config(_oidc(claim="email"))
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0},
        {"name": "logbook", "index": 1, "access": ["user:alice@example.com"]},
        {"name": "control", "index": 2, "access": ["user:alice@example.com"]},
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _coded(findings, "duplicate_access_principal") == []


def test_lint_reports_an_unreadable_access_value_without_raising() -> None:
    """`entry_is_shared` refuses a value the vocabulary does not recognise
    rather than reading it as an owner-only card, and the two shared-card rules
    ask it about RAW roster entries. Linting is how the operator learns the
    value is bad, so those rules absorb the refusal: the run reports it, along
    with everything else it found, instead of ending on it."""
    # Arrange
    config = _auth_config(_oidc(claim="email"))
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0},
        {"name": "logbook", "index": 1, "access": "maybe"},
        {"name": "control", "index": 2, "access": "any", "oidc_subject": "svc@example.com"},
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert len(_coded(_errors(findings), "invalid_user_access")) == 1
    # The good shared card is still reached: the guard skips the unreadable
    # entry, it does not stand the rules down.
    assert len(_coded(_warnings(findings), "shared_card_subject")) == 1


def test_lint_domain_principals_differing_only_in_case_are_an_error() -> None:
    """The resolver ASCII-lower-cases a `domain:` value, and the login side
    folds the asserted domain the same way, so these two are one principal
    wherever they are read — and the pair is invisible in the resolved set."""
    # Arrange
    config = _principal_config(_oidc(claim="email"), ["domain:Example.com", "domain:example.com"])

    # Act
    findings = lint_web_terminals(config)

    # Assert
    offenders = _coded(_errors(findings), "duplicate_access_principal")
    assert len(offenders) == 1
    assert "domain:Example.com" in offenders[0].message
    assert "domain:example.com" in offenders[0].message
    assert "domains compare without regard to case" in offenders[0].message


def test_lint_shared_card_subject_warning_quotes_the_authored_access() -> None:
    """Every shared form reaches this rule, not only `any`, so the remedy may
    not name a key half these findings do not have."""
    # Arrange
    config = _auth_config(_oidc(claim="email"))
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0},
        {
            "name": "logbook",
            "index": 1,
            "access": ["domain:example.com"],
            "oidc_subject": "svc@example.com",
        },
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    offenders = _coded(_warnings(findings), "shared_card_subject")
    assert len(offenders) == 1
    assert "['domain:example.com']" in offenders[0].message
    assert "access: any" not in offenders[0].message
    assert "narrow it to access: own" in offenders[0].message


def test_lint_access_principals_under_the_default_method_report_nothing() -> None:
    """`token` is the default method and the other posture that stands no wall.
    The three admission rules stay silent there for the reason `access: any`
    does: overlays concatenate the roster, so a passive base carries the key
    its armed host variant needs, and a finding here would fire on every build
    of a config that is correct for the variant that uses it. The ``none``
    sibling above covers the other wall-less posture; the two are not
    redundant."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0},
        {
            "name": "logbook",
            "index": 1,
            "access": ["domain:example.com", "user:Bob@example.com", "user:bob@example.com"],
        },
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _coded(findings, "access_principal_without_idp") == []
    assert _coded(findings, "access_domain_without_email_claim") == []
    assert _coded(findings, "duplicate_access_principal") == []
    assert _coded(findings, "invalid_user_access") == []


def test_lint_duplicate_subject_gate_sees_a_list_valued_shared_card() -> None:
    """The whole-rule gate asks whether ANY card is shared, and a principal list
    is a shared card exactly as `access: any` is. Before the vocabulary the gate
    tested one literal, so a roster whose only shared card is a list would have
    skipped the ambiguity the sidecar refuses."""
    # Arrange
    config = _auth_config(_oidc(claim="email"))
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0, "oidc_subject": "thorsten@example.org"},
        {"name": "alice-admin", "index": 1, "oidc_subject": "thorsten@example.org"},
        {"name": "logbook", "index": 2, "access": ["domain:example.com"]},
    ]

    # Act
    findings = lint_web_terminals(config)

    # Assert
    offenders = _coded(_errors(findings), "shared_card_duplicate_subject")
    assert len(offenders) == 1
    assert "'alice'" in offenders[0].message


# --- profile altitude: the same engine over a build profile's `config:` block -


def _profile_config(**web_terminals_overrides: object) -> dict:
    """A profile `config:` block in the shape the shipped presets use: dotted
    keys, with the whole module subtree under one literal
    `modules.web_terminals` key."""
    web_terminals: dict = {
        "enabled": True,
        "image_source": "local",
        "default_tier": "readonly",
        "users": [
            {"name": "alice", "index": 0, "tier": "readonly"},
            {"name": "bob", "index": 1, "tier": "readonly"},
        ],
        "renders": {
            "readonly": tier_render(
                "readonly",
                "ca-readonly",
                project_path="../ca-readonly",
                build_profile="demo",
            ),
        },
    }
    web_terminals.update(web_terminals_overrides)
    return {
        "deploy.fqdn": "127.0.0.1",
        "modules.web_terminals": web_terminals,
    }


def test_lint_profile_config_accepts_a_well_formed_config_block() -> None:
    """A profile whose roster and catalog are sound reports nothing."""
    # Act
    findings = lint_profile_config(_profile_config())

    # Assert
    assert findings == []


def test_lint_profile_config_skips_the_checks_a_profile_cannot_answer() -> None:
    """`project_path` points at a directory the build has not rendered yet, and
    `build_profile` still holds the preset name `osprey init` will rewrite. The
    deploy-time pass reports that; the profile-time pass must not."""
    # Arrange
    config = _profile_config()

    # Act
    profile_findings = lint_profile_config(config)
    rendered_findings = lint_web_terminals(
        {"modules": {"web_terminals": config["modules.web_terminals"]}}
    )

    # Assert
    assert profile_findings == []
    # The root says nothing about the switch doors, so it floors them and the
    # unread default_tier might lift them: the deploy-time pass cannot tell.
    assert {f.code for f in _errors(rendered_findings)} == {
        "web_terminals.render_build_profile_not_a_delta",
        "web_terminals.render_privileges_unknown",
    }


def test_lint_profile_config_reports_a_duplicate_roster_entry() -> None:
    """Multi-user checks are the point of running at this altitude at all."""
    # Arrange
    config = _profile_config(users=[{"name": "alice", "index": 0}, {"name": "alice", "index": 1}])

    # Act
    findings = lint_profile_config(config)

    # Assert
    assert any(f.code == "web_terminals.duplicate_user" for f in _errors(findings))


def test_lint_profile_config_reports_a_port_collision_with_a_declared_service() -> None:
    """A `config:` block that sets a service port puts it in the collision set."""
    # Arrange
    config = _profile_config()
    # The second user's web-terminal port: a facility service parked on a port
    # the layout has already spent is what the rule is for.
    config["services.event_dispatcher.port"] = default_port("web", 1)

    # Act
    findings = lint_profile_config(config)

    # Assert
    overlap = [f for f in _errors(findings) if f.code == "web_terminals.port_overlap"]
    assert any("services.event_dispatcher.port" in f.message for f in overlap)


def test_lint_profile_config_lets_a_deeper_dotted_key_refine_the_subtree() -> None:
    """`modules.web_terminals.enabled: false` beside a whole
    `modules.web_terminals:` subtree wins, the way `osprey build` applies them —
    a profile that switches the module off must lint as switched off. This is
    exactly how the bundled tier presets inherit their parent's catalog."""
    # Arrange
    config = _profile_config(users=[{"name": "alice", "index": 0}, {"name": "alice", "index": 1}])
    config["modules.web_terminals.enabled"] = False

    # Act
    findings = lint_profile_config(config)

    # Assert
    assert findings == []


def test_lint_profile_config_ignores_a_config_block_that_omits_the_module() -> None:
    """A profile that never mentions the module lints clean."""
    # Act
    findings = lint_profile_config(
        {
            "control_system.type": "virtual_accelerator",
            "control_system.connector.virtual_accelerator.serving": "in_process",
        }
    )

    # Assert
    assert findings == []


# --- write posture: a read-only-looking render that inherits an armed block -

_WRITE_HOLE_CODE = "web_terminals.tier_inherits_armed_connector"


def _write_posture_config(tmp_path, delta_config: dict, **profile_keys: object) -> dict:
    """A profile whose one referenced render is a delta beside it, written with
    *delta_config* as its own `config:` block. Extra `profile_keys` land in the
    profile's own block — the layer the delta is merged over."""
    (tmp_path / TIERS_DIRNAME).mkdir(exist_ok=True)
    (tmp_path / TIERS_DIRNAME / "tier.yml").write_text(
        yaml.safe_dump({"name": "Tier", "config": delta_config})
    )
    config = _profile_config(
        default_tier="tier",
        users=[{"name": "alice", "index": 0, "tier": "tier"}],
        **{
            "renders": {
                "tier": tier_render(
                    "tier",
                    "ca-tier",
                    project_path="../ca-tier",
                    build_profile=f"{TIERS_DIRNAME}/tier.yml",
                ),
            }
        },
    )
    config.update(profile_keys)
    return config


@pytest.mark.parametrize(
    "flat_key",
    [
        # The write hole this check was written for — the delta pins the flat key
        # off while the profile it is merged over arms one connector type — no longer
        # opens. Each document's retired leaves are rewritten to `control_system.writes`
        # before any merge (PR-3), so the delta states `never`, the tier overrides the
        # root, and the render resolves `never`: nothing to report.
        pytest.param(False, id="readonly-tier-over-an-armed-connector-block"),
        # Nothing is hidden from an author who wrote `writes_enabled: true`: that
        # render claims no read-only posture for an inherited block to contradict.
        pytest.param(True, id="render-arms-the-flat-key"),
    ],
)
def test_lint_a_render_over_an_armed_connector_block_is_not_a_write_hole(
    tmp_path, flat_key: bool
) -> None:
    # Arrange
    config = _write_posture_config(
        tmp_path,
        {"control_system.writes_enabled": flat_key},
        **{"control_system.connector.epics.writes_enabled": True},
    )

    # Act
    findings = lint_profile_config(config, profile_root=tmp_path)

    # Assert
    assert [f for f in findings if f.code == _WRITE_HOLE_CODE] == []


def test_lint_render_that_pins_the_inherited_block_itself_is_not_a_write_hole(
    tmp_path,
) -> None:
    """Pinning the block off is the fix the message asks for, so the same
    profile with that one line added must lint clean."""
    # Arrange
    config = _write_posture_config(
        tmp_path,
        {
            "control_system.writes_enabled": False,
            "control_system.connector.epics.writes_enabled": False,
        },
        **{"control_system.connector.epics.writes_enabled": True},
    )

    # Act
    findings = lint_profile_config(config, profile_root=tmp_path)

    # Assert
    assert [f for f in findings if f.code == _WRITE_HOLE_CODE] == []


def test_lint_render_that_arms_the_block_itself_is_not_a_write_hole(tmp_path) -> None:
    """The shape the shipped simulator tier has: the delta writes BOTH the flat
    false and the one block it arms, so nothing about its posture is inherited.
    Read off the merged document these two cases are the same keys with the same
    values, which is why this check reads the authored file instead."""
    # Arrange
    config = _write_posture_config(
        tmp_path,
        {
            "control_system.writes_enabled": False,
            "control_system.connector.virtual_accelerator.writes_enabled": True,
        },
    )

    # Act
    findings = lint_profile_config(config, profile_root=tmp_path)

    # Assert
    assert [f for f in findings if f.code == _WRITE_HOLE_CODE] == []


def test_lint_render_that_says_nothing_about_write_posture_is_not_a_write_hole(
    tmp_path,
) -> None:
    """A delta with no posture of its own inherits both keys and claims
    neither. There is no contradiction to report — the whole answer is the
    profile's, and it is the profile's to fix."""
    # Arrange
    config = _write_posture_config(
        tmp_path,
        {"web.theme": "main"},
        **{
            "control_system.writes_enabled": False,
            "control_system.connector.epics.writes_enabled": True,
        },
    )

    # Act
    findings = lint_profile_config(config, profile_root=tmp_path)

    # Assert
    assert [f for f in findings if f.code == _WRITE_HOLE_CODE] == []


def test_lint_write_hole_stays_closed_through_a_nested_spelling(tmp_path) -> None:
    """The inherited block may be written as a nested subtree rather than as one
    dotted key; the rewrite reads every spelling, so the nested block is `allowed`
    at the root and the delta's `never` still wins."""
    # Arrange
    config = _write_posture_config(
        tmp_path,
        {"control_system.writes_enabled": False},
        control_system={"connector": {"epics": {"writes_enabled": True}}},
    )

    # Act
    findings = lint_profile_config(config, profile_root=tmp_path)

    # Assert
    assert [f for f in findings if f.code == _WRITE_HOLE_CODE] == []


@pytest.mark.parametrize(
    ("tier_word", "root_word"),
    [
        ("asked", "allowed"),
        ("allowed", "asked"),
        ("asked", "never"),
        ("never", "asked"),
        ("never", "allowed"),
    ],
)
def test_lint_a_tier_word_over_a_root_word_is_not_a_write_hole(
    tmp_path, tier_word, root_word
) -> None:
    """An authored arming word claims no read-only posture, and an authored `never`
    is the last layer, so it wins: the chain resolves to what the tier wrote."""
    # Arrange
    config = _write_posture_config(tmp_path, {WRITES_KEY: tier_word}, **{WRITES_KEY: root_word})

    # Act
    findings = lint_profile_config(config, profile_root=tmp_path)

    # Assert
    assert [f for f in findings if f.code == _WRITE_HOLE_CODE] == []


@pytest.mark.parametrize("resolved", ["allowed", "asked"])
def test_lint_write_hole_names_the_word_the_chain_resolves_to(
    tmp_path, monkeypatch, resolved
) -> None:
    """The guard's one reachable shape: the chain disagrees with the authored `never`.
    The merge cannot produce it today, so the chain is stated here directly."""
    # Arrange
    config = _write_posture_config(tmp_path, {WRITES_KEY: "never"})
    chain = lint._TierLayers(
        layers=({WRITES_KEY: resolved},),
        authored={WRITES_KEY: "never"},
        source=f"{TIERS_DIRNAME}/tier.yml",
        is_delta=True,
    )
    monkeypatch.setattr(lint, "_profile_tier_layers", lambda *_a, **_k: chain)

    # Act
    findings = lint_profile_config(config, profile_root=tmp_path)

    # Assert
    [finding] = [f for f in findings if f.code == _WRITE_HOLE_CODE]
    assert finding.severity == "error"
    assert f"sets {WRITES_KEY}: never" in finding.message
    assert f"resolves {WRITES_KEY}: {resolved} from" in finding.message


def test_lint_write_hole_skips_an_authored_word_that_is_not_never(tmp_path, monkeypatch) -> None:
    """`asked` is not a read-only claim, whatever the rest of the chain says."""
    # Arrange
    config = _write_posture_config(tmp_path, {WRITES_KEY: "asked"})
    chain = lint._TierLayers(
        layers=({WRITES_KEY: "allowed"},),
        authored={WRITES_KEY: "asked"},
        source=f"{TIERS_DIRNAME}/tier.yml",
        is_delta=True,
    )
    monkeypatch.setattr(lint, "_profile_tier_layers", lambda *_a, **_k: chain)

    # Act
    findings = lint_profile_config(config, profile_root=tmp_path)

    # Assert
    assert [f for f in findings if f.code == _WRITE_HOLE_CODE] == []


@pytest.mark.parametrize(
    ("layers", "expected"),
    [
        pytest.param((), False, id="no-layers"),
        pytest.param(({}, {}), False, id="silent-chain-is-never"),
        pytest.param(({WRITES_KEY: "allowed"},), True, id="allowed"),
        pytest.param(({WRITES_KEY: "asked"},), True, id="asked"),
        pytest.param(({WRITES_KEY: "never"},), False, id="never"),
        pytest.param(({WRITES_KEY: "asked"}, {WRITES_KEY: "never"}), False, id="never-last"),
        pytest.param(({WRITES_KEY: "never"}, {WRITES_KEY: "asked"}), True, id="asked-last"),
        pytest.param(({WRITES_KEY: "asked"}, {}), True, id="silent-layer-inherits"),
        pytest.param(({WRITES_KEY: True},), False, id="raw-non-string-is-never"),
        pytest.param(({WRITES_KEY: "on"},), False, id="retired-word-is-never"),
    ],
)
def test_layers_allow_writes_reads_the_resolved_word(layers, expected) -> None:
    assert lint._layers_allow_writes(*layers) is expected


@pytest.mark.parametrize(
    ("layer", "expected"),
    [
        ({WRITES_KEY: "never"}, "never"),
        ({WRITES_KEY: "asked"}, "asked"),
        ({WRITES_KEY: "allowed"}, "allowed"),
        ({}, None),
    ],
)
def test_layer_writes_returns_the_word_the_layer_states(layer, expected) -> None:
    assert lint._layer_writes(layer) == expected


def test_lint_shared_render_refuses_asked() -> None:
    """Only the literal `never` is a shared login's pin: `asked` arms."""
    # Arrange / Act
    findings = lint.lint_shared_render({"config": {WRITES_KEY: "asked"}, "hooks": []})

    # Assert
    [finding] = findings
    assert finding.code == "web_terminals.shared_render_holds_privilege"
    assert f"{WRITES_KEY} is not pinned to never" in finding.message


def test_lint_rendered_project_reports_no_write_hole(tmp_path) -> None:
    """A rendered config.yml is one composed document with no authored layer
    left in it, so every key in it reads as written down and there is no
    question to ask. The check runs at profile altitude only."""
    # Arrange
    project_dir = tmp_path / "als-assistant"
    project_dir.mkdir()
    (project_dir / "Dockerfile").write_text("FROM scratch\n")
    (project_dir / "config.yml").write_text(
        yaml.safe_dump(
            {
                "project_name": "als-assistant",
                "control_system": {
                    "writes_enabled": False,
                    "connector": {"epics": {"writes_enabled": True}},
                },
            }
        )
    )
    config = _render_config(
        web_terminals={
            "image_source": "local",
            "renders": {
                "assistant": tier_render(
                    "assistant",
                    "als-assistant",
                    project_path=str(project_dir),
                    build_profile=f"{TIERS_DIRNAME}/assistant.yml",
                ),
            },
        }
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert [f for f in findings if f.code == _WRITE_HOLE_CODE] == []


@pytest.mark.parametrize("tier", ["readonly", "readwrite", "admin"])
def test_lint_shipped_write_posture_tiers_report_no_write_hole(tmp_path: Path, tier: str) -> None:
    """Every shipped tier writes its own posture down in full — the read-only
    one pins each block off beside the flat key, and the two write-capable ones
    pin the flat key false and arm the one block they mean to arm. A finding
    against any of them would refuse our own reference stack."""
    # Arrange: the bundled tier file beside the profile, as `osprey init` writes it.
    import shutil

    from osprey.cli.build_profile import _presets_dir

    (tmp_path / "tiers").mkdir()
    shutil.copy(_presets_dir() / "tiers" / f"{tier}.yml", tmp_path / "tiers" / f"{tier}.yml")
    config = _profile_config(
        default_tier=tier,
        users=[{"name": "alice", "index": 0, "tier": tier}],
    )
    del config["modules.web_terminals"]["renders"]
    del config["modules.web_terminals"]["default_tier"]

    # Act
    findings = lint_profile_config(config, profile_root=tmp_path)

    # Assert: the tier was read, and holds no write hole.
    assert [f.code for f in findings if f.code == "web_terminals.render_privileges_unknown"] == []
    assert [f.message for f in findings if f.code == _WRITE_HOLE_CODE] == []


def test_lint_preset_render_over_an_armed_parent_is_closed_by_construction(
    tmp_path, monkeypatch
) -> None:
    """The same shape on the other authoring path: a catalog entry naming a
    bundled preset whose parent arms one connector block. The preset's own flat
    `false` is `never` and overrides the parent's `allowed`, so the render
    resolves `never` and there is no hole."""
    # Arrange
    from osprey.cli import build_profile_presets

    presets_dir = tmp_path / "presets"
    presets_dir.mkdir()
    (presets_dir / "facility-base.yml").write_text(
        yaml.safe_dump(
            {
                "name": "Facility Base",
                "config": {"control_system.connector.epics.writes_enabled": True},
            }
        )
    )
    (presets_dir / "facility-readonly.yml").write_text(
        yaml.safe_dump(
            {
                "name": "Facility Read-Only",
                "extends": "facility-base",
                "config": {"control_system.writes_enabled": False},
            }
        )
    )
    # A bundled preset is "the profile directory IS the presets directory":
    # `is_bundled_preset_dir` reads the directory from here, so these two
    # resolve as bundled presets rather than as ordinary profiles.
    monkeypatch.setattr(build_profile_presets, "_presets_dir", lambda: presets_dir)
    config = _profile_config(
        default_tier="tier",
        users=[{"name": "alice", "index": 0, "tier": "tier"}],
        **{
            "renders": {
                "tier": tier_render(
                    "tier", "ca-tier", project_path="../ca-tier", build_profile="facility-readonly"
                ),
            }
        },
    )

    # Act
    findings = lint_profile_config(config)

    # Assert
    assert [f for f in findings if f.code == _WRITE_HOLE_CODE] == []


def _shipped_preset_names() -> list[str]:
    """Every bundled preset name, so a newly shipped one is covered without an
    edit here."""
    from osprey.cli.build_profile import list_presets

    return sorted(list_presets())


@pytest.mark.parametrize("preset", _shipped_preset_names())
def test_every_shipped_preset_lints_clean_at_profile_altitude(preset: str) -> None:
    """The engine runs on every profile `osprey profile validate` and
    `osprey build` check, so a shipped preset that failed it would reject our
    own reference build."""
    # Arrange
    import yaml

    from osprey.cli.build_profile import _presets_dir

    profile = yaml.safe_load((_presets_dir() / f"{preset}.yml").read_text())

    # Act: the bundled tiers/ and apps/ sit beside the preset, as a
    # materialized repo's sit beside its profile.yml.
    findings = lint_profile_config(profile.get("config") or {}, profile_root=_presets_dir())

    # Assert
    assert [f.message for f in findings] == []


def test_profile_config_errors_returns_only_blocking_messages() -> None:
    """The gate the commands call: warnings and notes are advisory and must not
    reach it, or an inert `nginx_image` typo would fail a build."""
    # Arrange
    config = _profile_config(nginx_image="   ")  # an empty image is a WARN
    config["modules.web_terminals"]["users"] = [
        {"name": "alice", "index": 0},
        {"name": "alice", "index": 1},
    ]

    # Act
    messages = profile_config_errors(config)

    # Assert
    assert any("duplicate name(s)" in message for message in messages)
    assert not any("nginx_image" in message for message in messages)


#: Every name that reaches the web-stack lint engine, directly or through a
#: wrapper. A new entry point into the engine adds one line here — which is the
#: point: the guard below is only as good as this list is complete.
LINT_ENTRY_POINTS = (
    "lint_profile_config",
    "profile_config_errors",
    # The command surfaces' shared merge-then-lint pairing
    # (osprey.cli.build_profile_deploy). Calling it from `validate()` would
    # wire the engine in just as surely as calling the lint directly.
    "deploy_aware_config_errors",
)


def test_the_engine_is_not_wired_into_build_profile_validate() -> None:
    """`BuildProfile.validate()` also runs during profile RESOLUTION, which
    `osprey init` goes through — running the engine there pre-empts that
    command's own render validator, which reports every unusable catalog entry
    at once. The engine belongs to the commands; this pins that it stayed there.
    """
    # Arrange
    import inspect

    from osprey.cli.build_profile_model import BuildProfile

    source = inspect.getsource(BuildProfile.validate)

    # Assert
    for entry_point in LINT_ENTRY_POINTS:
        assert entry_point not in source, f"{entry_point} reached BuildProfile.validate()"


# ---------------------------------------------------------------------------
# Roles resolved into renders (Task 4.2 wiring)
#
# Once `effective_tier` routes a roster `role:` into a render at lint's two
# roster walks, the EXISTING render rules answer the role's render too. That
# is why the authorization parser deliberately added no "a role's render is in
# the catalog" rule of its own — it would report the same config twice.
# ---------------------------------------------------------------------------


def _role_config(role_tier: str, *, catalog: dict | None = None) -> dict:
    """A clean config whose sole roster entry reaches its render through a role."""
    config = copy.deepcopy(_CLEAN_CONFIG)
    web = config["modules"]["web_terminals"]
    web["users"] = [{"name": "alice", "index": 0, "role": "operator"}]
    web["authorization"] = {"roles": {"operator": {"tier": role_tier}}}
    if catalog is not None:
        # Beside the default tier, so the role's render is not the default.
        web["renders"] = {**web["renders"], **catalog}
        config["registry"] = {"url": "registry.example.org"}
    return config


def test_lint_role_naming_an_uncatalogued_render_is_the_unknown_tier_finding() -> None:
    """THE wiring proof: a role bound to a render the catalog has never heard of
    is caught by the existing unknown-render rule, reached through
    `effective_tier`. No new rule, and no duplicate report."""
    # Arrange
    config = _role_config(
        "ghost", catalog={"cli": tier_render("cli", "cli", build_profile="p.yml")}
    )

    # Act
    codes = [f.code for f in _errors(lint_web_terminals(config))]

    # Assert
    assert "web_terminals.unknown_tier_reference" in codes
    assert codes.count("web_terminals.unknown_tier_reference") == 1


def test_lint_role_bound_render_is_checked_like_a_pinned_one() -> None:
    """lint's `_referenced_render_names` walk reaches a role-bound render, so
    the per-render rules (here: registry mode's `build_profile` requirement)
    apply to it. A role must not be a way to skip a check a pin cannot skip."""
    # Arrange
    config = _role_config("gui", catalog={"gui": tier_render("gui", "als-gui", build_profile=None)})

    # Act
    codes = [f.code for f in _errors(lint_web_terminals(config))]

    # Assert
    assert "web_terminals.render_missing_build_profile" in codes


def test_lint_role_bound_render_in_the_catalog_is_clean() -> None:
    """The feature's working shape must not itself be a finding."""
    # Arrange
    config = _role_config(
        "gui",
        catalog={"gui": tier_render("gui", "als-gui", build_profile=f"{TIERS_DIRNAME}/gui.yml")},
    )

    # Act / Assert
    assert _errors(lint_web_terminals(config)) == []


def test_lint_entry_carrying_both_a_render_and_a_role_is_an_error() -> None:
    """Both bind the same slot, so which one governs is unwritten — and a later
    edit to the role's render would silently not reach this entry. Lint is the
    friendly half of the pair `effective_tier` raises on."""
    # Arrange
    config = _role_config(
        "gui",
        catalog={"gui": tier_render("gui", "als-gui", build_profile=f"{TIERS_DIRNAME}/gui.yml")},
    )
    config["modules"]["web_terminals"]["users"][0]["tier"] = "cli"

    # Act
    codes = [f.code for f in _errors(lint_web_terminals(config))]

    # Assert
    assert "web_terminals.conflicting_user_tier_and_role" in codes
    # The ambiguity IS the finding: the entry is not also reported for whichever
    # of the two the lint pass might otherwise have preferred.
    assert "web_terminals.unknown_role_reference" not in codes


def test_lint_conflicting_tier_and_role_survives_an_undeclared_role() -> None:
    """The conflict is a roster shape, so it is reported whether or not the role
    itself is declared — and it replaces the undeclared-role finding."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0, "tier": "cli", "role": "nope"}
    ]

    # Act
    codes = [f.code for f in _errors(lint_web_terminals(config))]

    # Assert
    assert "web_terminals.conflicting_user_tier_and_role" in codes
    assert "web_terminals.unknown_role_reference" not in codes


# ---------------------------------------------------------------------------
# The one inert role source left in the stanza
#
# Its former sibling — a roster `role:` under `oidc` — is NOT inert any more:
# the render resolves that entry's render from it and the sidecar cross-checks
# the ID token's role against it. `claims` has no such second job.
# ---------------------------------------------------------------------------

_CLAIMS_STANZA = {
    "roles": {"operator": {"tier": "cli"}},
    "claims": {"claim": "groups", "map": {"als-operators": "operator"}},
}


def _claims_config(method: str) -> dict:
    """A clean auth config carrying a full `claims:` block under ``method``."""
    config = _auth_config({"method": method} if method != "none" else {"method": "none"})
    config["modules"]["web_terminals"]["authorization"] = copy.deepcopy(_CLAIMS_STANZA)
    return config


@pytest.mark.parametrize("method", ["password", "token", "none"])
def test_lint_a_claims_block_without_single_sign_on_is_a_warning(method: str) -> None:
    """No ID token arrives under either method, so the map is never read: the
    roles it names are silently never granted, and the config looks live."""
    # Act
    findings = lint_web_terminals(_claims_config(method))

    # Assert
    codes = [f.code for f in _warnings(findings)]
    assert codes.count("web_terminals.authorization_claims_without_oidc") == 1
    # Inert, not wrong — a facility staging a move to SSO writes exactly this.
    assert "web_terminals.authorization_claims_without_oidc" not in [
        f.code for f in _errors(findings)
    ]


def test_lint_a_claims_block_under_oidc_is_silent() -> None:
    """The control: under single sign-on the block is exactly what it claims."""
    # Act
    findings = lint_web_terminals(_claims_config("oidc"))

    # Assert
    assert "web_terminals.authorization_claims_without_oidc" not in [f.code for f in findings]


def test_lint_a_roster_role_under_oidc_is_not_reported_as_inert() -> None:
    """The asymmetry, pinned. A roster `role:` under `oidc` binds the render
    the container is built from AND is the cross-check the sidecar refuses a
    disagreeing ID token against, so it is emitted under both methods and is
    never an inert source."""
    # Arrange
    config = _auth_config({"method": "oidc"})
    web = config["modules"]["web_terminals"]
    web["users"] = [{"name": "alice", "index": 0, "role": "operator"}]
    web["authorization"] = {"roles": {"operator": {"tier": "cli"}}}

    # Act
    codes = [f.code for f in lint_web_terminals(config)]

    # Assert — nothing calls the roster role inert, under any spelling.
    assert [code for code in codes if "inert" in code] == []
    assert "web_terminals.authorization_claims_without_oidc" not in codes


def test_lint_does_not_raise_on_an_incoherent_authorization_stanza_with_roles() -> None:
    """A report must show every finding rather than die on the first bad entry:
    lint's roster walks resolve leniently, and the stanza is its own finding."""
    # Arrange
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0, "role": "operator"}
    ]
    config["modules"]["web_terminals"]["authorization"] = {"roles": {"operator": {}}}

    # Act
    codes = [f.code for f in _errors(lint_web_terminals(config))]

    # Assert
    assert "web_terminals.invalid_authorization" in codes


# ---------------------------------------------------------------------------
# web_terminals.open_mode_egress
#
# The authoring-time voice of the deploy gate. Without it `osprey build` and
# `osprey scaffold web-terminals lint|render` bless a deployment that cannot
# come up, and the operator meets the refusal a step later than the edit that
# caused it. The rule and the gate are driven by the SAME predicate, which is
# what these tests are ultimately pinning: a lint that cleared what the gate
# refuses would be the worst of both surfaces.
# ---------------------------------------------------------------------------


def _open_mode_config(tmp_path, *, method: str = "none", deny: list[str] | None = None) -> dict:
    """A one-render roster on *method* whose rendered project ships exactly *deny*."""
    import json

    from osprey.agent_runner.tool_names import DENY_DEFAULTS

    project_dir = tmp_path / "als-assistant"
    (project_dir / ".claude").mkdir(parents=True)
    (project_dir / "Dockerfile").write_text("FROM scratch\n")
    (project_dir / "config.yml").write_text("project_name: als-assistant\n")
    (project_dir / ".claude" / "settings.json").write_text(
        json.dumps({"permissions": {"deny": list(DENY_DEFAULTS) if deny is None else deny}}),
        encoding="utf-8",
    )
    return _render_config(
        web_terminals={
            "image_source": "local",
            "auth": {"method": method},
            "users": [{"name": "alice", "index": 0, "tier": "assistant"}],
            "renders": {
                "assistant": tier_render(
                    "assistant", "als-assistant", project_path=str(project_dir)
                ),
            },
        }
    )


def test_lint_open_mode_render_that_may_reach_the_host_network_is_an_error(tmp_path) -> None:
    """The headline. Under `auth.method: none` nginx vouches for every terminal it
    proxies, so a render whose shipped settings lift the shell is one prompt away
    from a neighbour's session — and an authoring run must say so rather than
    leaving it to the start."""
    # Arrange
    from osprey.agent_runner.tool_names import DENY_DEFAULTS

    config = _open_mode_config(tmp_path, deny=[entry for entry in DENY_DEFAULTS if entry != "Bash"])

    # Act
    findings = lint_web_terminals(config, project_root=tmp_path)

    # Assert
    errors = [f for f in _errors(findings) if f.code == "web_terminals.open_mode_egress"]
    assert len(errors) == 1
    assert "'assistant' does not deny 'Bash'" in errors[0].message
    assert "auth.method to 'token'" in errors[0].message


def test_lint_open_mode_rule_and_the_deploy_gate_cannot_disagree(tmp_path) -> None:
    """The property that makes the rule worth having: it is the deploy gate's own
    predicate, not a second reading of it. A rule free to re-derive "which
    renders may reach the network" is a rule free to bless a start nobody can
    perform."""
    # Arrange
    from osprey.deployment.web_terminals.artifacts import (
        OpenModeEgressError,
        check_open_mode_requirements,
    )

    config = _open_mode_config(tmp_path, deny=["WebFetch"])

    # Act
    findings = lint_web_terminals(config, project_root=tmp_path)

    # Assert
    assert any(f.code == "web_terminals.open_mode_egress" for f in _errors(findings))
    with pytest.raises(OpenModeEgressError):
        check_open_mode_requirements(config, tmp_path)


def test_lint_open_mode_unrendered_render_is_told_to_render(tmp_path) -> None:
    """The fail-closed case with the remedy that clears it. A render with no
    rendered settings.json denies nothing this rule can see, and telling that
    operator to restore a deny entry points at a file that is not there."""
    # Arrange
    config = _open_mode_config(tmp_path)
    (tmp_path / "als-assistant" / ".claude" / "settings.json").unlink()

    # Act
    findings = lint_web_terminals(config, project_root=tmp_path)

    # Assert
    errors = [f for f in _errors(findings) if f.code == "web_terminals.open_mode_egress"]
    assert len(errors) == 1
    assert "'assistant' has no rendered .claude/settings.json on this host" in errors[0].message


def test_lint_a_walled_deployment_is_not_asked_the_open_question(tmp_path) -> None:
    """The gate is about what nginx vouches for, not about what a render may run:
    behind the magic-link wall a render with a shell is a deliberate, documented
    posture and must not be flagged."""
    # Arrange
    from osprey.agent_runner.tool_names import DENY_DEFAULTS

    config = _open_mode_config(
        tmp_path, method="token", deny=[entry for entry in DENY_DEFAULTS if entry != "Bash"]
    )

    # Act
    findings = lint_web_terminals(config, project_root=tmp_path)

    # Assert
    assert not any(f.code == "web_terminals.open_mode_egress" for f in findings)


def test_lint_open_mode_with_the_shipped_deny_list_reports_nothing(tmp_path) -> None:
    """The negative control: the ordinary open deployment, rendered from
    `deny_defaults`, draws no finding — or this rule would refuse a posture
    nobody could satisfy without hand-editing an artifact."""
    # Arrange
    config = _open_mode_config(tmp_path)

    # Act
    findings = lint_web_terminals(config, project_root=tmp_path)

    # Assert
    assert not any(f.code == "web_terminals.open_mode_egress" for f in findings)


# --- shared cards on privileged tiers --------------------------------------


def _shipped_profile_config() -> dict:
    """The shipped `demo` host preset, resolved and deep-copied.

    The one roster shape the shared-card guard exists for: a privileged
    `admin` tier (carol) behind a login, unprivileged tiers beside it.
    """
    from osprey.cli.build_profile import resolve_build_profile

    resolved, _profile_dir = resolve_build_profile(None, "demo")
    return copy.deepcopy(resolved.config)


def _shipped_profile_root() -> Path:
    """The directory the shipped `demo` preset lives in.

    Its `tiers/` and `apps/` files are the renders a profile-altitude lint
    reads, so the shared-card guard sees the `admin` tier's privileges.
    """
    from osprey.cli.build_profile import resolve_build_profile

    _resolved, profile_dir = resolve_build_profile(None, "demo")
    return Path(profile_dir)


def test_lint_shared_card_on_a_privileged_tier_is_an_error() -> None:
    """`access: any` on the card that resolves to the setup-patch-capable
    `admin` render hands the deployment-editing surfaces to every roster
    login — an ERROR naming the entry, the privileges and the remedy."""
    # Arrange
    config = _shipped_profile_config()
    for user in config["modules.web_terminals"]["users"]:
        if user["name"] == "carol":
            user["access"] = "any"

    # Act
    findings = lint_profile_config(config, profile_root=_shipped_profile_root())

    # Assert
    offenders = [f for f in _errors(findings) if f.code == "web_terminals.shared_card_privileged"]
    assert len(offenders) == 1
    assert "'carol'" in offenders[0].message
    assert "'admin'" in offenders[0].message
    assert "access: own" in offenders[0].message
    assert "[" not in offenders[0].message


def test_lint_shared_card_on_an_unprivileged_tier_reports_nothing() -> None:
    """Sharing bob's `readonly` card is the feature — no finding."""
    # Arrange
    config = _shipped_profile_config()
    for user in config["modules.web_terminals"]["users"]:
        if user["name"] == "bob":
            user["access"] = "any"

    # Act
    findings = lint_profile_config(config, profile_root=_shipped_profile_root())

    # Assert
    assert not any(f.code == "web_terminals.shared_card_privileged" for f in findings)


def test_lint_owner_only_privileged_card_draws_no_shared_finding() -> None:
    """The shipped preset unchanged: carol's admin card is owner-only, which
    is the existing login rule's domain — this rule stays silent."""
    # Arrange
    config = _shipped_profile_config()

    # Act
    findings = lint_profile_config(config, profile_root=_shipped_profile_root())

    # Assert
    assert not any(f.code == "web_terminals.shared_card_privileged" for f in findings)


def test_lint_domain_card_on_a_privileged_tier_is_an_error() -> None:
    """The shape this whole feature adds, on the one card it must not be added
    to: a domain grant on the setup-patch-capable `admin` render hands the
    deployment-editing surfaces to a whole institution. The rule reads the
    resolved principal set, so it sees this exactly as it sees `access: any`."""
    # Arrange
    config = _shipped_profile_config()
    for user in config["modules.web_terminals"]["users"]:
        if user["name"] == "carol":
            user["access"] = ["domain:example.com"]

    # Act
    findings = lint_profile_config(config, profile_root=_shipped_profile_root())

    # Assert
    offenders = [f for f in _errors(findings) if f.code == "web_terminals.shared_card_privileged"]
    assert len(offenders) == 1
    assert "'carol'" in offenders[0].message
    assert "'domain:example.com'" in offenders[0].message
    assert "'admin'" in offenders[0].message


def test_lint_user_card_on_a_privileged_tier_is_an_error() -> None:
    """Naming one person is still naming somebody other than the card's own
    user, so the privileged card is still shared. Narrowing the grant does not
    make the render safe to hand over, and the rule must not read a one-member
    list as if it were owner-only."""
    # Arrange
    config = _shipped_profile_config()
    for user in config["modules.web_terminals"]["users"]:
        if user["name"] == "carol":
            user["access"] = ["user:carol@example.com"]

    # Act
    findings = lint_profile_config(config, profile_root=_shipped_profile_root())

    # Assert
    offenders = [f for f in _errors(findings) if f.code == "web_terminals.shared_card_privileged"]
    assert len(offenders) == 1
    assert "'carol'" in offenders[0].message
    assert "'user:carol@example.com'" in offenders[0].message


def test_lint_self_only_card_on_a_privileged_tier_reports_nothing() -> None:
    """`[self]` is the explicit spelling of owner-only — the same resolved set
    as `access: own` and as an unwritten key — so the privileged card is not
    shared and the rule stays silent. The dividing line is the resolved set,
    not the spelling."""
    # Arrange
    config = _shipped_profile_config()
    for user in config["modules.web_terminals"]["users"]:
        if user["name"] == "carol":
            user["access"] = ["self"]

    # Act
    findings = lint_profile_config(config, profile_root=_shipped_profile_root())

    # Assert
    assert not any(f.code == "web_terminals.shared_card_privileged" for f in findings)
    assert not any(f.code == "web_terminals.invalid_user_access" for f in findings)


# --- landing names ------------------------------------------------------------


def _with_landing_groups(config: dict, groups: list[dict]) -> dict:
    config = copy.deepcopy(config)
    config["modules"]["web_terminals"]["landing"] = {"groups": groups}
    return config


_HIDDEN_USERS = [{"type": "users", "names": "hidden"}]


def test_lint_hidden_names_under_token_is_refused_naming_login_url() -> None:
    """Under token the name card is the way in, so the refusal names the verb that mints it."""
    # Arrange
    config = _with_landing_groups(_auth_config({"method": "token"}), _HIDDEN_USERS)

    # Act
    findings = _coded(lint_web_terminals(config), "landing_names_hidden_without_sign_in")

    # Assert
    assert len(findings) == 1
    assert findings[0].severity == "error"
    assert "osprey users login-url" in findings[0].message
    assert "groups[0]" in findings[0].message


def test_lint_hidden_names_under_the_default_posture_is_refused() -> None:
    """No `auth` stanza is token, so the same refusal applies."""
    # Arrange
    config = _with_landing_groups(_CLEAN_CONFIG, _HIDDEN_USERS)

    # Act
    findings = _coded(lint_web_terminals(config), "landing_names_hidden_without_sign_in")

    # Assert
    assert len(findings) == 1
    assert findings[0].severity == "error"


def test_lint_hidden_names_under_open_mode_is_refused() -> None:
    """Under none nobody signs in, so the button has nowhere to send anyone."""
    # Arrange
    config = _with_landing_groups(_auth_config({"method": "none"}), _HIDDEN_USERS)

    # Act
    findings = _coded(lint_web_terminals(config), "landing_names_hidden_without_sign_in")

    # Assert
    assert len(findings) == 1
    assert findings[0].severity == "error"
    assert "auth.method: none" in findings[0].message


@pytest.mark.parametrize("auth", [{"method": "password"}, _oidc()], ids=["password", "oidc"])
def test_lint_hidden_names_behind_a_login_wall_is_clean(auth: dict) -> None:
    """A login in front of the roster is what the button opens."""
    # Arrange
    config = _with_landing_groups(_auth_config(auth), _HIDDEN_USERS)

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _coded(findings, "landing_names_hidden_without_sign_in") == []
    assert _coded(findings, "invalid_landing_names") == []


@pytest.mark.parametrize("value", ["Hidden", True, None, "none"])
def test_lint_names_value_must_be_shown_or_hidden(value: object) -> None:
    """Any other value would render the cards the operator meant to hide."""
    # Arrange
    config = _with_landing_groups(
        _auth_config({"method": "password"}), [{"type": "users", "names": value}]
    )

    # Act
    findings = _coded(lint_web_terminals(config), "invalid_landing_names")

    # Assert
    assert len(findings) == 1
    assert findings[0].severity == "error"


def test_lint_names_on_a_links_section_is_refused() -> None:
    """Only a `type: users` section reads `names`."""
    # Arrange
    config = _with_landing_groups(
        _auth_config({"method": "password"}),
        [{"type": "users"}, {"type": "links", "label": "Tools", "links": [], "names": "hidden"}],
    )

    # Act
    findings = _coded(lint_web_terminals(config), "invalid_landing_names")

    # Assert
    assert len(findings) == 1
    assert "groups[1]" in findings[0].message


@pytest.mark.parametrize(
    "auth",
    [{"method": "token"}, {"method": "none"}, {"method": "password"}, _oidc()],
    ids=["token", "none", "password", "oidc"],
)
def test_lint_shown_names_are_clean_under_every_method(auth: dict) -> None:
    """`shown` is the default rendering, valid under every posture."""
    # Arrange
    config = _with_landing_groups(_auth_config(auth), [{"type": "users", "names": "shown"}])

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _coded(findings, "landing_names_hidden_without_sign_in") == []
    assert _coded(findings, "invalid_landing_names") == []


def test_lint_hidden_names_under_an_unknown_method_reports_only_the_method() -> None:
    """An unknown method is reported once, with no confused follow-on finding."""
    # Arrange
    config = _with_landing_groups(_auth_config({"method": "basic"}), _HIDDEN_USERS)

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _coded(findings, "unknown_auth_method")
    assert _coded(findings, "landing_names_hidden_without_sign_in") == []


def test_profile_config_errors_refuses_hidden_names_under_token() -> None:
    """The refusal reaches `osprey build` and `osprey profile validate`."""
    # Arrange
    config = _profile_config(landing={"groups": [{"type": "users", "names": "hidden"}]})

    # Act
    messages = profile_config_errors(config)

    # Assert
    assert any("names: hidden" in message for message in messages)


# --- per-card control identity ------------------------------------------------


def _control_identity_config(users: list, auth: object | None = None) -> dict:
    """A clean config whose roster is *users*, under *auth* when given."""
    config = _auth_config(auth) if auth is not None else copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = users
    return config


def _control_identity_findings(findings: list[Finding]) -> list[Finding]:
    return [f for f in findings if "control_identity" in f.code]


def test_lint_control_identity_valid_value_reports_nothing() -> None:
    """An owner-only card carrying a passwd-safe, unreserved name is clean."""
    # Arrange
    config = _control_identity_config(
        [{"name": "alice", "control_identity": "ahellert"}, {"name": "bob"}]
    )

    # Act
    findings = lint_web_terminals(config)

    # Assert
    assert _control_identity_findings(findings) == []


@pytest.mark.parametrize("value", ["", 7, None, "Alice", "alice:x", "root", "osprey", "backup"])
def test_lint_control_identity_invalid_value_is_an_error(value: object) -> None:
    """A value the container would refuse is refused by lint first, as an ERROR
    carrying the exact invalid-value code and naming the entry."""
    # Arrange
    config = _control_identity_config([{"name": "alice", "control_identity": value}, "bob"])

    # Act
    findings = _control_identity_findings(lint_web_terminals(config))

    # Assert
    assert [(f.severity, f.code) for f in findings] == [
        ("error", "web_terminals.invalid_user_control_identity")
    ]
    assert "'alice'" in findings[0].message


def test_lint_control_identity_on_a_shared_card_is_an_error() -> None:
    """A shared card writes as whoever opens it, so a fixed name is an ERROR."""
    # Arrange
    config = _control_identity_config(
        [{"name": "alice"}, {"name": "logbook", "access": "any", "control_identity": "logbook"}]
    )

    # Act
    findings = _control_identity_findings(lint_web_terminals(config))

    # Assert
    assert [(f.severity, f.code) for f in findings] == [
        ("error", "web_terminals.shared_card_control_identity")
    ]
    assert "'logbook'" in findings[0].message


def test_lint_control_identity_differing_subjects_is_an_error() -> None:
    """One value on two cards whose subjects name different people is an ERROR."""
    # Arrange
    config = _control_identity_config(
        [
            {"name": "alice", "oidc_subject": "a@example.org", "control_identity": "ops"},
            {"name": "bob", "oidc_subject": "b@example.org", "control_identity": "ops"},
        ],
        auth=_oidc(),
    )

    # Act
    findings = _control_identity_findings(lint_web_terminals(config))

    # Assert
    errors = _errors(findings)
    assert [f.code for f in errors] == ["web_terminals.duplicate_control_identity"]
    assert "'alice'" in errors[0].message and "'bob'" in errors[0].message
    assert "a@example.org" not in errors[0].message


def test_lint_control_identity_one_person_on_two_cards_is_at_most_a_warn() -> None:
    """The same subject on two cards is one person holding two cards: never an
    ERROR, and any finding is the collision WARN."""
    # Arrange
    config = _control_identity_config(
        [
            {"name": "alice", "oidc_subject": "a@example.org", "control_identity": "ahellert"},
            {"name": "alice2", "oidc_subject": "a@example.org", "control_identity": "ahellert"},
        ],
        auth=_oidc(),
    )

    # Act
    findings = _control_identity_findings(lint_web_terminals(config))

    # Assert
    assert _errors(findings) == []
    assert all(
        (f.severity, f.code) == ("warn", "web_terminals.control_identity_collision")
        for f in findings
    )


def test_lint_control_identity_case_only_subject_difference_under_email_is_a_warn() -> None:
    """Under an `email` claim the sidecar folds case, so subjects differing only
    in case are one mailbox: the shared value is a WARN, not an ERROR."""
    # Arrange
    config = _control_identity_config(
        [
            {"name": "alice", "oidc_subject": "Alice@example.org", "control_identity": "ops"},
            {"name": "alice2", "oidc_subject": "alice@example.org", "control_identity": "ops"},
        ],
        auth=_oidc(claim="email"),
    )

    # Act
    findings = _control_identity_findings(lint_web_terminals(config))

    # Assert
    assert _errors(findings) == []
    assert [(f.severity, f.code) for f in findings] == [
        ("warn", "web_terminals.control_identity_collision")
    ]


def test_lint_control_identity_case_only_subject_difference_under_sub_is_an_error() -> None:
    """Under the default claim subjects compare exactly, so a case-only
    difference names two people and the shared value is an ERROR."""
    # Arrange
    config = _control_identity_config(
        [
            {"name": "alice", "oidc_subject": "Alice@example.org", "control_identity": "ops"},
            {"name": "alice2", "oidc_subject": "alice@example.org", "control_identity": "ops"},
        ],
        auth=_oidc(),
    )

    # Act
    findings = _control_identity_findings(lint_web_terminals(config))

    # Assert
    assert [f.code for f in _errors(findings)] == ["web_terminals.duplicate_control_identity"]


def test_lint_control_identity_equal_to_another_roster_name_is_a_warn() -> None:
    """A value naming another roster entry may credit writes to that user: WARN."""
    # Arrange
    config = _control_identity_config([{"name": "alice", "control_identity": "bob"}, "bob"])

    # Act
    findings = _control_identity_findings(lint_web_terminals(config))

    # Assert
    assert [(f.severity, f.code) for f in findings] == [
        ("warn", "web_terminals.control_identity_collision")
    ]
    assert "'alice'" in findings[0].message


@pytest.mark.parametrize("auth", [None, {"method": "token"}])
def test_lint_control_identity_value_checks_run_without_a_login(auth: object) -> None:
    """Under `none` or `token` the value checks still run, and lint says
    nothing more about a carried key than those checks do."""
    # Arrange
    config = _control_identity_config(
        [{"name": "alice", "control_identity": "root"}, {"name": "bob", "control_identity": "bb"}],
        auth=auth,
    )

    # Act
    findings = _control_identity_findings(lint_web_terminals(config))

    # Assert
    assert [(f.severity, f.code) for f in findings] == [
        ("error", "web_terminals.invalid_user_control_identity")
    ]


def test_lint_control_identity_unknown_auth_method_still_checks_values() -> None:
    """An auth.method naming no method degrades the claim to the default; the
    value checks still run."""
    # Arrange
    config = _control_identity_config(
        [{"name": "alice", "control_identity": 7}, "bob"], auth={"method": "kerberos"}
    )

    # Act
    findings = _control_identity_findings(lint_web_terminals(config))

    # Assert
    assert [f.code for f in findings] == ["web_terminals.invalid_user_control_identity"]


def test_lint_control_identity_shipped_preset_reports_nothing() -> None:
    """The shipped demo preset gains no control-identity finding."""
    # Arrange
    config = _shipped_profile_config()

    # Act
    findings = lint_profile_config(config, profile_root=_shipped_profile_root())

    # Assert
    assert _control_identity_findings(findings) == []


# --- live writers without a control identity -----------------------------------

_LIVE_WRITER_CODE = "web_terminals.live_writer_without_control_identity"

# A render that writes to the facility's real machine: `live` is the baseline
# and the tier arms writes.
_LIVE_WRITER_DELTA = {
    "control_system.type": "epics",
    "control_system.writes": "allowed",
}


def _live_writer_config(
    tmp_path,
    delta_config: dict | None = None,
    *,
    auth: object = None,
    user: dict | None = None,
) -> dict:
    """A walled profile whose one card runs a layer beside it."""
    config = _write_posture_config(
        tmp_path, _LIVE_WRITER_DELTA if delta_config is None else delta_config
    )
    web_terminals = config["modules.web_terminals"]
    web_terminals["auth"] = {"method": "password"} if auth is None else auth
    web_terminals["users"] = [{"name": "alice", "index": 0, "tier": "tier", **(user or {})}]
    return config


def _live_writer_findings(findings: list[Finding]) -> list[Finding]:
    return [f for f in findings if f.code == _LIVE_WRITER_CODE]


def test_lint_live_writer_without_control_identity_is_a_warn(tmp_path) -> None:
    """An owner-only card behind a wall whose render arms writes on `live`,
    with no control_identity, is one WARN naming the user and the remedy."""
    # Arrange
    config = _live_writer_config(tmp_path)

    # Act
    findings = _live_writer_findings(lint_profile_config(config, profile_root=tmp_path))

    # Assert
    assert [f.severity for f in findings] == ["warn"], findings
    assert "'alice'" in findings[0].message
    assert "control_identity" in findings[0].message


def test_lint_live_writer_armed_by_a_nested_tier_key_is_a_warn(tmp_path) -> None:
    """The tier key spelled inside a ``control_system:`` block arms `live` too."""
    # Arrange
    config = _live_writer_config(
        tmp_path, {"control_system": {"type": "epics", "writes": "allowed"}}
    )

    # Act
    findings = _live_writer_findings(lint_profile_config(config, profile_root=tmp_path))

    # Assert
    assert len(findings) == 1, findings


@pytest.mark.parametrize("word", ["allowed", "asked"])
def test_lint_live_writer_acknowledgment_runs_for_both_arming_words(tmp_path, word) -> None:
    """Both words reach the real machine; the WARN names the one the render holds."""
    # Arrange
    config = _live_writer_config(tmp_path, {"control_system.type": "epics", WRITES_KEY: word})

    # Act
    findings = _live_writer_findings(lint_profile_config(config, profile_root=tmp_path))

    # Assert
    [finding] = findings
    assert finding.severity == "warn"
    assert f"{WRITES_KEY}: {word} reaches the live machine" in finding.message


def test_lint_live_writer_on_a_never_tier_reports_nothing(tmp_path) -> None:
    # Arrange
    config = _live_writer_config(tmp_path, {"control_system.type": "epics", WRITES_KEY: "never"})

    # Act
    findings = _live_writer_findings(lint_profile_config(config, profile_root=tmp_path))

    # Assert
    assert findings == []


@pytest.mark.parametrize(
    "user",
    [
        # Setting control_identity is the remedy the WARN asks for.
        pytest.param({"control_identity": "ahellert"}, id="with-control-identity"),
        # A shared card must not carry one person's identity, so it is not asked for.
        pytest.param({"access": "any"}, id="on-a-shared-card"),
    ],
)
def test_lint_live_writer_with_nothing_to_ask_reports_nothing(tmp_path, user: dict) -> None:
    # Arrange
    config = _live_writer_config(tmp_path, user=user)

    # Act
    findings = lint_profile_config(config, profile_root=tmp_path)

    # Assert
    assert _live_writer_findings(findings) == []


def test_lint_live_writer_rule_reads_a_rendered_render(tmp_path) -> None:
    """At deploy altitude the rendered render `config.yml` is the document."""
    # Arrange
    render_dir = tmp_path / "build" / "ca-tier"
    render_dir.mkdir(parents=True)
    (render_dir / "config.yml").write_text(
        yaml.safe_dump({"control_system": {"type": "epics", "writes": "allowed"}})
    )
    config = _auth_config({"method": "password"})
    web_terminals = config["modules"]["web_terminals"]
    web_terminals["users"] = [{"name": "alice", "index": 0, "tier": "tier"}]
    web_terminals["default_tier"] = "tier"
    web_terminals["renders"] = {
        "tier": tier_render("tier", "ca-tier", project_path="build/ca-tier"),
    }

    # Act
    findings = _live_writer_findings(lint_web_terminals(config, project_root=tmp_path))

    # Assert
    assert [f.severity for f in findings] == ["warn"], findings


def test_lint_walled_mock_deployment_armed_for_writes_reports_nothing(tmp_path) -> None:
    """A mock deployment's `live` does not resolve, so it is not live — and the
    rule never falls back to the armed flat key."""
    # Arrange
    config = _live_writer_config(
        tmp_path,
        {
            "control_system.type": "virtual_accelerator",
            "control_system.connector.virtual_accelerator.serving": "in_process",
            "control_system.writes": "allowed",
        },
    )

    # Act
    findings = lint_profile_config(config, profile_root=tmp_path)

    # Assert
    assert _live_writer_findings(findings) == []


@pytest.mark.parametrize("auth", [{"method": "none"}, {"method": "token"}])
def test_lint_live_writer_on_an_unwalled_deployment_reports_nothing(tmp_path, auth) -> None:
    """With no login wall there is no person behind a card to name."""
    # Arrange
    config = _live_writer_config(tmp_path, auth=auth)

    # Act
    findings = lint_profile_config(config, profile_root=tmp_path)

    # Assert
    assert _live_writer_findings(findings) == []


def test_lint_live_writer_rule_is_silent_on_the_shipped_preset() -> None:
    """The shipped demo preset produces no live-writer finding."""
    # Arrange
    config = _shipped_profile_config()

    # Act
    findings = lint_profile_config(config, profile_root=_shipped_profile_root())

    # Assert
    assert _live_writer_findings(findings) == []


_SIMULATOR_BASELINE_DELTA = {
    "control_system.type": "virtual_accelerator",
    "control_system.writes": "allowed",
    "control_system.connector.epics.timeout_s": 5.0,
}


def test_lint_unauthored_live_beside_a_simulator_baseline_is_not_reached(tmp_path) -> None:
    """A `live` block with no gateways or probe_channel is never switched to, so
    an `allowed` tier on a simulator baseline writes nothing there to attribute."""
    # Arrange
    config = _live_writer_config(tmp_path, dict(_SIMULATOR_BASELINE_DELTA))

    # Act
    findings = lint_profile_config(config, profile_root=tmp_path)

    # Assert
    assert _live_writer_findings(findings) == []


def test_lint_switchable_live_beside_a_simulator_baseline_is_a_live_writer(tmp_path) -> None:
    """Once `live` names its gateways and a probe_channel, the switch can move an
    `allowed` session onto it, and the card must say who is writing."""
    # Arrange
    gateway = {"address": "gw.example.org", "port": 5064}
    config = _live_writer_config(
        tmp_path,
        {
            **_SIMULATOR_BASELINE_DELTA,
            "control_system.connector.epics.probe_channel": "SR:DCCT",
            "control_system.connector.epics.gateways": {
                "read_only": dict(gateway),
                "write_access": dict(gateway),
            },
        },
    )

    # Act
    findings = lint_profile_config(config, profile_root=tmp_path)

    # Assert
    assert [f.severity for f in _live_writer_findings(findings)] == ["warn"], findings


# --- profile altitude: the tiers/ and apps/ files are the renders -------------


def _tier_files_profile(tmp_path: Path, *, tiers: list[str], apps: list[str]) -> Path:
    """A profile directory holding one empty `tiers/<name>.yml` per tier and
    one `apps/<name>.yml` per app — what `osprey init` materializes."""
    for dirname, names in (("tiers", tiers), ("apps", apps)):
        (tmp_path / dirname).mkdir(exist_ok=True)
        for name in names:
            (tmp_path / dirname / f"{name}.yml").write_text("{}\n", encoding="utf-8")
    return tmp_path


def _profile_web_terminals(users: list, *, default_tier: str = "ops") -> dict:
    """A profile `config:` block with no catalog of its own — no `renders`, no
    `renders` — so the tier files beside the profile are the only catalog."""
    return {
        "registry.url": "registry.example.org:5050",
        "modules.web_terminals": {
            "enabled": True,
            "default_tier": default_tier,
            "users": users,
        },
    }


def test_lint_profile_tier_files_are_the_tier_catalog(tmp_path) -> None:
    """A profile names its tiers by the files in `tiers/`, never by a catalog in
    `profile.yml`; a roster naming those tiers draws no unknown-tier or
    missing-catalog finding."""
    # Arrange
    profile_root = _tier_files_profile(tmp_path, tiers=["ops", "viewer"], apps=["logbook"])
    config = _profile_web_terminals(
        [{"name": "alice", "index": 0}, {"name": "bob", "index": 1, "tier": "viewer"}]
    )

    # Act
    findings = lint_profile_config(config, profile_root=profile_root)

    # Assert
    codes = {f.code for f in _errors(findings)}
    assert "web_terminals.unknown_tier_reference" not in codes
    assert "web_terminals.unknown_default_tier" not in codes
    assert "web_terminals.requires_catalog" not in codes


def test_lint_profile_tier_with_no_tier_file_is_an_error(tmp_path) -> None:
    """A tier the profile names but holds no file for is reported against the
    file that is missing — and an app file does not stand in for a tier."""
    # Arrange
    profile_root = _tier_files_profile(tmp_path, tiers=["ops"], apps=["logbook"])
    config = _profile_web_terminals(
        [
            {"name": "alice", "index": 0, "tier": "ghost"},
            {"name": "bob", "index": 1, "tier": "logbook"},
        ]
    )

    # Act
    findings = lint_profile_config(config, profile_root=profile_root)

    # Assert
    unknown = [f for f in _errors(findings) if f.code == "web_terminals.unknown_tier_reference"]
    assert any("'alice'" in f.message and "tiers/ghost.yml" in f.message for f in unknown)
    assert any("'bob'" in f.message and "tiers/logbook.yml" in f.message for f in unknown)


def test_lint_profile_tier_files_do_not_mutate_the_caller_config(tmp_path) -> None:
    """The projection is the lint's own view; the profile config it was handed
    gains no `renders` key."""
    # Arrange
    profile_root = _tier_files_profile(tmp_path, tiers=["ops"], apps=[])
    config = _profile_web_terminals([{"name": "alice", "index": 0}])

    # Act
    lint_profile_config(config, profile_root=profile_root)

    # Assert
    assert "renders" not in config["modules.web_terminals"]


# ── The history page ─────────────────────────────────────────────────────────
#
# The history page's origin, its scope values, its readers' carriers and who is
# starting a deployment that records host sessions: the rules about the page are
# this lint's, asked where the page is deployed and with no store in sight.

#: Password sign-in over TLS, which is what deploys the history page.
_HISTORY_WEB = {"tls": {"enabled": True}, "auth": {"method": "password"}}


def _history_config(web=None, **top):
    return {"modules": {"web_terminals": {"enabled": True, **_HISTORY_WEB, **(web or {})}}, **top}


def _history_codes(config, prefix="web_terminals.") -> list[str]:
    history = (
        "history",
        "history_origin",
        "unbound_history_role",
        "invalid_history",
        "history_carrier_collision",
    )
    return [
        f.code
        for f in lint.lint_web_terminals(config)
        if f.code.startswith(prefix) and any(word in f.code for word in history)
    ]


def _history_one(config, code: str):
    (finding,) = [f for f in lint.lint_web_terminals(config) if f.code == code]
    return finding


def test_an_external_origin_needs_a_history_origin_beside_it() -> None:
    web = {"external_origin": "https://osprey.lab.example"}
    finding = _history_one(_history_config(web), "web_terminals.history_origin_required")
    assert finding.severity == "error"
    assert "modules.web_terminals.history_origin" in finding.message
    web["history_origin"] = "https://osprey.lab.example:8443"
    assert _history_codes(_history_config(web)) == []


def test_the_two_origins_share_a_host() -> None:
    web = {
        "external_origin": "https://osprey.lab.example",
        "history_origin": "https://history.lab.example",
    }
    finding = _history_one(_history_config(web), "web_terminals.history_origin_host")
    assert finding.severity == "error"
    assert "'history.lab.example'" in finding.message and "'osprey.lab.example'" in finding.message
    web["history_origin"] = "https://OSPREY.lab.example:8443"
    assert _history_codes(_history_config(web)) == []


@pytest.mark.parametrize(
    "origin",
    ["osprey.lab.example", "https://h/", "https://h/path", "ftp://h", "https://h:port", "", 7],
)
def test_a_history_origin_is_an_origin_and_nothing_else(origin) -> None:
    config = _history_config({"history_origin": origin})
    assert _history_one(config, "web_terminals.invalid_history_origin").severity == "error"


def test_a_history_origin_alone_is_allowed() -> None:
    config = _history_config({"history_origin": "https://osprey.lab.example:8443"})
    assert _history_codes(config) == []


@pytest.mark.parametrize("port", ["10002", 0, 70000, True])
def test_a_history_port_is_a_port(port) -> None:
    finding = _history_one(
        _history_config({"history_port": port}), "web_terminals.invalid_history_port"
    )
    assert "modules.web_terminals.history_port" in finding.message


def test_without_the_history_page_there_is_no_history_origin_to_check() -> None:
    """Token sign-in serves no history page, so ``history_origin`` is read by nothing."""
    config = {
        "modules": {
            "web_terminals": {
                "enabled": True,
                "tls": {"enabled": True},
                "auth": {"method": "token"},
                "external_origin": "https://osprey.lab.example",
                "history_port": "not a port",
            }
        }
    }
    codes = [f.code for f in lint.lint_web_terminals(config)]
    assert "web_terminals.history_origin_required" not in codes
    assert "web_terminals.invalid_history_port" not in codes


def test_no_history_rule_names_the_retired_reader_keys() -> None:
    retired_web_keys = [
        key.rsplit(".", 1)[1]
        for key in RETIRED_CONFIG_KEYS
        if key.startswith("modules.web_terminals.")
    ]
    assert len(retired_web_keys) == 2, retired_web_keys
    web = {"external_origin": "https://osprey.lab.example", "history_port": "x"}
    for finding in lint.lint_web_terminals(_history_config(web)):
        for key in retired_web_keys:
            assert key not in finding.message
        assert "readers' origin" not in finding.message


def _record_readers(config, *names: str):
    config["agent_record"] = {"readers": [{"name": name} for name in names]}
    return config


def test_jean_luc_and_jean_underscore_luc_share_a_carrier_suffix() -> None:
    """The sidecar's reader carriers are keyed by the agent record's reader names."""
    config = _record_readers(_history_config(), "jean-luc", "jean_luc", "carol")
    finding = _history_one(config, lint.HISTORY_CARRIER_COLLISION)
    assert finding.severity == "error"
    assert "agent_record.readers 'jean-luc' and 'jean_luc'" in finding.message
    assert "JEAN_LUC" in finding.message
    assert lint.history_carrier_collision_problems(_history_config()) == []


def test_a_carrier_collision_is_refused_only_with_the_page() -> None:
    with_page = _record_readers(_history_config(), "jean-luc", "jean_luc")
    assert lint.HISTORY_CARRIER_COLLISION in _history_codes(with_page)
    no_page = _record_readers(
        {"modules": {"web_terminals": {"enabled": True, "auth": {"method": "token"}}}},
        "jean-luc",
        "jean_luc",
    )
    assert lint.HISTORY_CARRIER_COLLISION not in _history_codes(no_page)
    assert lint.history_preflight_problems(no_page) == []


def test_the_history_preflight_holds_the_carrier_rule() -> None:
    config = _record_readers(_history_config(), "jean-luc", "jean_luc")
    ((problem, remedy),) = lint.history_preflight_problems(config)
    assert "'jean-luc' and 'jean_luc'" in problem and remedy == "Rename one of them"
    assert lint.history_preflight_problems(_history_config()) == []


def _roles_web(**extra):
    return {
        "users": [{"name": "alice", "index": 0, "role": "operator", "history": "own"}],
        "authorization": {
            "roles": {
                "operator": {"tier": "operator"},
                "lead": {"tier": "operator", "history": "all"},
            },
        },
        **extra,
    }


def test_history_all_on_a_role_nobody_holds_draws_a_warning() -> None:
    finding = _history_one(_history_config(_roles_web()), "web_terminals.unbound_history_role")
    assert finding.severity == "warn"
    assert "roles.lead" in finding.message


def test_a_roster_bound_role_is_bound() -> None:
    web = _roles_web()
    web["users"].append({"name": "bob", "index": 1, "role": "lead"})
    assert "web_terminals.unbound_history_role" not in _history_codes(_history_config(web))


@pytest.mark.parametrize("wrong", [["lead"], {"lead": 1}, 7, None])
def test_a_wrong_typed_role_or_claim_target_binds_nothing_and_raises_nothing(wrong) -> None:
    web = _roles_web()
    web["users"].append({"name": "bob", "index": 1, "role": wrong})
    web["authorization"]["claims"] = {"claim": "groups", "map": {"lab-leads": wrong}}
    assert "web_terminals.unbound_history_role" in _history_codes(_history_config(web))


def test_a_claim_granted_role_is_bound() -> None:
    web = _roles_web()
    web["authorization"]["claims"] = {"claim": "groups", "map": {"lab-leads": "lead"}}
    assert "web_terminals.unbound_history_role" not in _history_codes(_history_config(web))


@pytest.mark.parametrize("value", ["everyone", "All", True, None, ["all"]])
def test_history_is_own_or_all_on_a_user_and_on_a_role(value) -> None:
    web = _roles_web()
    web["users"][0]["history"] = value
    finding = _history_one(_history_config(web), "web_terminals.invalid_history")
    assert finding.severity == "error" and "'alice'" in finding.message

    web = _roles_web()
    web["authorization"]["roles"]["operator"]["history"] = value
    message = _history_one(_history_config(web), "web_terminals.invalid_history").message
    assert "roles.operator" in message


def test_a_history_value_is_checked_without_the_page_too() -> None:
    web = _roles_web()
    web["users"][0]["history"] = "everyone"
    web["auth"] = {"method": "token"}
    assert "web_terminals.invalid_history" in _history_codes(_history_config(web))


def test_a_different_runtime_account_draws_an_advisory() -> None:
    config = {"deployment": {"host_identity": "builder"}}
    (said,) = lint.host_identity_advisories(config, "operator")
    assert "'builder'" in said and "'operator'" in said


def test_the_same_account_an_unasked_command_and_an_unstamped_config_draw_none() -> None:
    config = {"deployment": {"host_identity": "builder"}}
    assert lint.host_identity_advisories(config, "builder") == []
    assert lint.host_identity_advisories(config, None) == []
    assert lint.host_identity_advisories({}, "operator") == []


def test_the_account_whose_login_the_build_derived_the_identity_from_draws_none() -> None:
    config = {"deployment": {"host_identity": "gmartino"}}
    assert lint.host_identity_advisories(config, "GMartino") == []
    assert lint.host_identity_advisories(config, "gmartino") == []
    (said,) = lint.host_identity_advisories(config, "GMartini")
    assert "'gmartino'" in said and "'GMartini'" in said


def test_a_start_says_so_and_goes_on(tmp_path, monkeypatch) -> None:
    from osprey.deployment import container_lifecycle

    said: list[str] = []
    monkeypatch.setattr(container_lifecycle, "_required_env_problems", lambda *a, **k: [])
    monkeypatch.setattr(container_lifecycle, "_unreleased_pin_problem", lambda *a, **k: None)
    monkeypatch.setattr(container_lifecycle, "_invoking_account", lambda: "operator")
    monkeypatch.setattr(container_lifecycle, "_warn_fact", said.append)
    monkeypatch.setattr(
        "osprey.agent_record.credentials.credential_file_problems", lambda *a, **k: []
    )
    config = {"deployment": {"host_identity": "builder"}}

    container_lifecycle._collect_unmet_preconditions(
        config, tmp_path, {}, dev_mode=False, web_terminals_enabled=False
    )

    assert said == lint.host_identity_advisories(config, "operator")
    assert len(said) == 1


def test_osprey_up_refuses_a_start_over_a_carrier_collision(tmp_path, monkeypatch) -> None:
    from osprey.deployment import container_lifecycle
    from osprey.deployment.errors import UnmetPreconditionsError

    monkeypatch.setattr(container_lifecycle, "_required_env_problems", lambda *a, **k: [])
    monkeypatch.setattr(container_lifecycle, "_unreleased_pin_problem", lambda *a, **k: None)
    monkeypatch.setattr(
        "osprey.agent_record.credentials.credential_file_problems", lambda *a, **k: []
    )
    config = _record_readers(_history_config(), "jean-luc", "jean_luc")
    with pytest.raises(UnmetPreconditionsError) as raised:
        container_lifecycle._collect_unmet_preconditions(
            config, tmp_path, {}, dev_mode=False, web_terminals_enabled=False
        )
    assert "'jean-luc' and 'jean_luc'" in str(raised.value.reason)
    container_lifecycle._collect_unmet_preconditions(
        _history_config(), tmp_path, {}, dev_mode=False, web_terminals_enabled=False
    )


def test_lint_username_matching_a_deployed_apps_audit_identity_is_an_error() -> None:
    """The scaffold-time half of the render's refusal: the finding names the
    roster entry and the application whose identity it takes."""
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = ["knob", "bob"]
    config["services"]["knob-panel"] = {"app": "knob", "audit_identity": "knob"}
    config["deployed_services"] = ["knob-panel"]

    findings = [
        f
        for f in _errors(lint_web_terminals(config))
        if f.code == "web_terminals.reserved_audit_identity"
    ]

    assert len(findings) == 1
    assert "'knob'" in findings[0].message and "application 'knob'" in findings[0].message


_PASSWORD_INVALID = "web_terminals.invalid_user_password"
_PASSWORD_UNUSED = "web_terminals.user_password_unused"


def _password_roster(method: str, *users: object) -> dict:
    """A profile-altitude config under ``method`` whose roster is ``users``."""
    config = _auth_config({"method": method})
    config["modules"]["web_terminals"]["users"] = list(users)
    return config


def _with_code(findings: list[Finding], code: str) -> list[Finding]:
    return [f for f in findings if f.code == code]


@pytest.mark.parametrize("value", [1234, True, None, ["a"], {"a": "b"}, 1.5])
def test_lint_a_non_string_roster_password_is_an_error(value: object) -> None:
    """YAML reads an unquoted `1234` as a number; a password nobody typed is a lockout."""
    config = _password_roster("password", {"name": "alice", "index": 0, "password": value})

    findings = _with_code(lint_web_terminals(config), _PASSWORD_INVALID)

    assert [f.severity for f in findings] == ["error"]
    assert "'alice'" in findings[0].message
    assert "must be a string" in findings[0].message


@pytest.mark.parametrize("value", ["", "   ", "\t"])
def test_lint_an_empty_roster_password_is_an_error(value: str) -> None:
    config = _password_roster("password", {"name": "alice", "index": 0, "password": value})

    findings = _with_code(lint_web_terminals(config), _PASSWORD_INVALID)

    assert [f.severity for f in findings] == ["error"]
    assert "is empty" in findings[0].message


def test_lint_an_invalid_roster_password_never_echoes_the_value() -> None:
    config = _password_roster(
        "password", {"name": "alice", "index": 0, "password": ["hunter2-in-a-list"]}
    )

    findings = lint_web_terminals(config)

    assert all("hunter2-in-a-list" not in f.message for f in findings)


def test_lint_a_roster_password_under_password_auth_is_silent() -> None:
    config = _password_roster(
        "password",
        {"name": "alice", "index": 0, "password": "alice"},
        {"name": "bob", "index": 1},
    )

    findings = lint_web_terminals(config)

    assert _with_code(findings, _PASSWORD_INVALID) == []
    assert _with_code(findings, _PASSWORD_UNUSED) == []


@pytest.mark.parametrize("method", ["token", "none", "oidc"])
def test_lint_a_roster_password_outside_password_auth_is_named_as_ignored(method: str) -> None:
    """No hash is provisioned under these methods, so the key must not read as live."""
    config = _password_roster(method, {"name": "alice", "index": 0, "password": "alice"})

    findings = _with_code(lint_web_terminals(config), _PASSWORD_UNUSED)

    assert [f.severity for f in findings] == ["warn"]
    message = findings[0].message
    assert "'alice'" in message
    assert repr(method) in message
    assert "ignored" in message


def test_lint_a_roster_password_with_no_auth_stanza_is_named_as_ignored() -> None:
    """An open deployment checks no password either."""
    config = copy.deepcopy(_CLEAN_CONFIG)
    config["modules"]["web_terminals"]["users"] = [
        {"name": "alice", "index": 0, "password": "alice"}
    ]

    findings = _with_code(lint_web_terminals(config), _PASSWORD_UNUSED)

    assert [f.severity for f in findings] == ["warn"]


def test_lint_a_shared_card_publishing_a_password_is_named_as_ignored() -> None:
    """A shared card is opened with the opener's own login."""
    config = _password_roster(
        "password",
        {"name": "alice", "index": 0, "password": "alice"},
        {"name": "ops", "index": 1, "access": "any", "password": "ops"},
    )

    findings = _with_code(lint_web_terminals(config), _PASSWORD_UNUSED)

    assert [f.severity for f in findings] == ["warn"]
    assert "'ops'" in findings[0].message
    assert "'alice'" not in findings[0].message


def _older_demo_config(tmp_path: Path) -> dict:
    """A networked deployment made from an older demo: its profile still declares
    the password under `env.defaults`, which nothing reads, and no roster entry
    publishes one."""
    (tmp_path / "profile.yml").write_text(
        "name: demo\nenv:\n  defaults:\n    OSPREY_AUTH_PW_ALICE: alice\n"
    )
    return _auth_config({"method": "password"}, fqdn="ops.example.org")


def test_lint_a_hash_of_the_demo_pair_is_refused_whatever_the_profile_says(
    tmp_path: Path,
) -> None:
    """The migration case: the `.env` line is gone and the stored hash is the
    username's. The login accepts a password anyone would try first."""
    config = _older_demo_config(tmp_path)
    (tmp_path / ".env.auth").write_text(f"OSPREY_AUTH_PW_HASH_ALICE={hash_password('alice')}\n")

    findings = _seeded(lint_web_terminals(config, project_root=tmp_path))

    assert [f.severity for f in findings] == ["error"]
    assert "'alice'" in findings[0].message
    assert "their own username" in findings[0].message
    assert "osprey users passwd alice" in findings[0].message


def test_lint_the_demo_pair_still_in_env_is_refused_before_the_first_start(
    tmp_path: Path,
) -> None:
    """No hash yet, and `.env` still holds the line an older `osprey init` wrote."""
    config = _older_demo_config(tmp_path)
    (tmp_path / ".env").write_text("OSPREY_AUTH_PW_ALICE=alice\n")

    assert len(_seeded(lint_web_terminals(config, project_root=tmp_path))) == 1


def test_lint_an_older_demo_whose_login_was_rotated_is_not_refused(tmp_path: Path) -> None:
    config = _older_demo_config(tmp_path)
    (tmp_path / ".env").write_text("OSPREY_AUTH_PW_ALICE=alice\n")
    (tmp_path / ".env.auth").write_text(f"OSPREY_AUTH_PW_HASH_ALICE={hash_password('chosen')}\n")

    assert _seeded(lint_web_terminals(config, project_root=tmp_path)) == []


def test_lint_nothing_reads_a_password_from_env_defaults(tmp_path: Path) -> None:
    """A default that reached neither `.env` nor a hash seeds nothing; the
    profile declaring it is refused where profiles are validated."""
    config = _older_demo_config(tmp_path)

    assert _seeded(lint_web_terminals(config, project_root=tmp_path)) == []


def test_lint_the_demo_pair_on_a_loopback_origin_is_not_refused(tmp_path: Path) -> None:
    config = _older_demo_config(tmp_path)
    config["deploy"] = {"fqdn": "127.0.0.1"}
    (tmp_path / ".env").write_text("OSPREY_AUTH_PW_ALICE=alice\n")

    assert _seeded(lint_web_terminals(config, project_root=tmp_path)) == []
