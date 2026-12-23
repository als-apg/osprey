"""The roster facts a login's container carries so the agent can be told who is signed in.

A roster entry's ``description`` travels as ``OSPREY_TERMINAL_DESCRIPTION`` on
that person's container, beside ``OSPREY_TERMINAL_PERSON``, and a shared login
carries ``OSPREY_TERMINAL_OPENERS``,
the roster's people keyed by a digest of the subject the sign-in forwards for
each. Both are per-container environment: the render a tier shares does not
change with them.
"""

from __future__ import annotations

import copy
import json

import yaml

from osprey.deployment.web_terminals.lint import lint_web_terminals
from osprey.deployment.web_terminals.render import render_web_terminals
from osprey.deployment.web_terminals.roster import normalize_users
from osprey.interfaces.web_terminal.signed_in import opener_key

from .test_render import _auth_config, _config, _open_config

DESCRIPTION = "OSPREY_TERMINAL_DESCRIPTION"
OPENERS = "OSPREY_TERMINAL_OPENERS"


def _env(config: dict, service: str) -> dict[str, str]:
    compose = yaml.safe_load(render_web_terminals(config)["docker-compose.web.yml"])
    return dict(
        item.split("=", 1) for item in compose["services"][service]["environment"] if "=" in item
    )


_PEOPLE = [
    {
        "name": "alice",
        "index": 0,
        "display_name": "Alice Example",
        "description": "accelerator physicist",
        "oidc_subject": "Alice@Example.org",
    },
    {"name": "bob", "index": 1, "oidc_subject": "bob@example.org"},
    {"name": "ops", "index": 2, "display_name": "Operations", "access": "any"},
]


def test_description_rides_on_its_own_login_only() -> None:
    config = _config(copy.deepcopy(_PEOPLE[:2]))

    assert _env(config, "web-alice")[DESCRIPTION] == "accelerator physicist"
    assert DESCRIPTION not in _env(config, "web-bob")


def test_a_shared_login_carries_no_description_of_its_own() -> None:
    """A shared login is no one person, so a description on it names nobody."""
    people = copy.deepcopy(_PEOPLE)
    people[2]["description"] = "the control-room console"

    env = _env(_auth_config(people), "web-ops")

    assert DESCRIPTION not in env
    assert "OSPREY_TERMINAL_PERSON" not in env


def test_description_is_trimmed_and_its_dollar_signs_survive_compose() -> None:
    people = [{"name": "alice", "index": 0, "description": "costs $5 a shot\n"}]

    artifact = render_web_terminals(_config(people))["docker-compose.web.yml"]

    assert '"OSPREY_TERMINAL_DESCRIPTION=costs $$5 a shot"' in artifact


def test_a_description_leaves_the_tier_render_shared() -> None:
    """Two people on one tier still run one image, with or without a description."""
    config = _config(copy.deepcopy(_PEOPLE[:2]))

    compose = yaml.safe_load(render_web_terminals(config)["docker-compose.web.yml"])
    services = compose["services"]
    assert services["web-alice"]["image"] == services["web-bob"]["image"]


def test_only_a_shared_login_carries_the_openers_table() -> None:
    config = _auth_config(copy.deepcopy(_PEOPLE))

    assert OPENERS in _env(config, "web-ops")
    assert OPENERS not in _env(config, "web-alice")
    assert OPENERS not in _env(config, "web-bob")


def test_password_sign_in_keys_each_person_by_roster_name() -> None:
    table = json.loads(_env(_auth_config(copy.deepcopy(_PEOPLE)), "web-ops")[OPENERS])

    assert table == {
        opener_key("alice"): {
            "name": "alice",
            "display_name": "Alice Example",
            "description": "accelerator physicist",
        },
        opener_key("bob"): {"name": "bob"},
    }


def test_oidc_sign_in_keys_each_person_by_canonical_subject_and_holds_no_subject() -> None:
    config = _auth_config(
        copy.deepcopy(_PEOPLE),
        method="oidc",
        oidc={"issuer": "https://sso.example.org", "claim": "email"},
    )

    raw = _env(config, "web-ops")[OPENERS]
    table = json.loads(raw)

    # The email claim compares case-insensitively, so the key is the folded spelling
    # the sidecar forwards.
    assert set(table) == {opener_key("alice@example.org"), opener_key("bob@example.org")}
    assert "example.org" not in raw


def test_oidc_person_without_a_subject_cannot_be_recognised_and_is_left_out() -> None:
    people = copy.deepcopy(_PEOPLE)
    del people[1]["oidc_subject"]
    config = _auth_config(people, method="oidc", oidc={"issuer": "https://sso.example.org"})

    table = json.loads(_env(config, "web-ops")[OPENERS])

    assert [person["name"] for person in table.values()] == ["alice"]


def test_open_posture_shared_login_carries_an_empty_table() -> None:
    """Nobody is forwarded without a sign-in; the table still marks the login shared."""
    env = _env(_open_config(copy.deepcopy(_PEOPLE)), "web-ops")

    assert json.loads(env[OPENERS]) == {}


def test_normalize_users_carries_description() -> None:
    (entry,) = normalize_users([{"name": "alice", "index": 0, "description": "physicist"}])

    assert entry["description"] == "physicist"


def _description_findings(description: object) -> list[str]:
    config = _config([{"name": "alice", "index": 0, "description": description}])
    findings = lint_web_terminals(config)
    return [f.code for f in findings if f.code == "web_terminals.invalid_user_description"]


def test_lint_accepts_a_one_line_description_and_a_trailing_line_break() -> None:
    assert _description_findings("accelerator physicist") == []
    assert _description_findings("accelerator physicist\n") == []


def test_lint_refuses_a_description_that_is_not_one_line_of_text() -> None:
    assert _description_findings(42) == ["web_terminals.invalid_user_description"]
    assert _description_findings("physicist\ninjector lead") == [
        "web_terminals.invalid_user_description"
    ]
