"""Which apps each render shows, resolved from the root app lines.

``resolve_card_selection`` reads every ``apps.<n>`` line of ``profile.yml``
against the roster and the tier files and answers, for the host render, each
tier file and each roster card, one ``AppChoice`` per application. ``host``
selects the host only; ``roster`` and ``tier:`` never do. An absent ``shown``
line keeps today's default (host plus each ``lists: add`` tier). With web
terminals disabled the host render is the single-user render, and card and
``user:`` members select nothing and raise nothing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.deployment.web_terminals.render_groups import (
    AppChoice,
    EffectiveResult,
    _shared_cards,
    deployment_profiles,
    resolve_card_selection,
)
from osprey.deployment.web_terminals.roster import sign_in_decides_tier
from osprey_connectors.errors import BuildProfileError
from tests.apps._contract import with_contract

APPS = ("knob", "dial")

PEOPLE: list[dict[str, Any]] = [
    {"name": "alice", "index": 0, "tier": "viewer", "oidc_subject": "alice@example.org"},
    {"name": "bob", "index": 1, "tier": "viewer", "oidc_subject": "bob@example.org"},
    {"name": "carol", "index": 2, "tier": "admin", "oidc_subject": "carol@example.org"},
    {"name": "dave", "index": 3, "tier": "admin", "oidc_subject": "dave@example.org"},
]


def _write_yaml(path: Path, body: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    return path


def _web_terminals(**extra: Any) -> dict[str, Any]:
    subtree: dict[str, Any] = {
        "enabled": True,
        "default_tier": "viewer",
        "users": [dict(person) for person in PEOPLE],
        "auth": {
            "method": "oidc",
            "allow_insecure_http": True,
            "oidc": {"issuer": "https://sso.example.org"},
        },
    }
    subtree.update(extra)
    return subtree


def _repo(
    tmp_path: Path,
    apps: dict[str, Any],
    *,
    web_terminals: dict[str, Any] | None = None,
    tiers: dict[str, dict[str, Any]] | None = None,
) -> Path:
    """A deployment with apps ``knob`` and ``dial``, tiers ``viewer`` and ``admin``."""
    for app in APPS:
        _write_yaml(
            tmp_path / "apps" / app / "app.yml",
            with_contract({"name": app, "containers": {app: {"runtime": "osprey"}}}),
        )
    wt = _web_terminals() if web_terminals is None else web_terminals
    _write_yaml(
        tmp_path / "profile.yml",
        {"name": "site", "apps": apps, "config": {"modules": {"web_terminals": wt}}},
    )
    for tier, body in (tiers or {"viewer": {}, "admin": {}}).items():
        _write_yaml(tmp_path / "tiers" / f"{tier}.yml", {"name": tier, **body})
    return tmp_path


def _resolve(root: Path):
    host, tiers = deployment_profiles(root)
    return resolve_card_selection(host, tiers)


def _app(apps: tuple[tuple[str, AppChoice], ...], name: str) -> AppChoice:
    return dict(apps)[name]


def _shown_cards(selection, app: str) -> set[str]:
    return {card for card, result in selection.cards.items() if _app(result.apps, app).shown}


def _refusal(root: Path) -> str:
    with pytest.raises(BuildProfileError) as excinfo:
        _resolve(root)
    return str(excinfo.value)


# ---------------------------------------------------------------------------
# Who a line selects
# ---------------------------------------------------------------------------


def test_a_tier_and_a_card_select_their_cards_and_not_the_host(tmp_path: Path) -> None:
    selection = _resolve(_repo(tmp_path, {"knob": {"shown": ["tier:admin", "alice"]}}))

    assert _shown_cards(selection, "knob") == {"carol", "dave", "alice"}
    assert _app(selection.host, "knob") == (False, False, None)
    assert _app(selection.tiers["admin"].apps, "knob").shown
    assert not _app(selection.tiers["viewer"].apps, "knob").shown


def test_host_selects_the_host(tmp_path: Path) -> None:
    selection = _resolve(_repo(tmp_path, {"knob": {"shown": ["host", "tier:admin"]}}))

    assert _app(selection.host, "knob").shown
    assert _shown_cards(selection, "knob") == {"carol", "dave"}


def test_roster_selects_every_person_but_never_the_host(tmp_path: Path) -> None:
    selection = _resolve(_repo(tmp_path, {"knob": {"shown": ["roster"]}}))

    assert _shown_cards(selection, "knob") == {"alice", "bob", "carol", "dave"}
    assert not _app(selection.host, "knob").shown


def test_an_absent_line_shows_the_app_on_the_host_and_on_add_tiers(tmp_path: Path) -> None:
    selection = _resolve(_repo(tmp_path, {"knob": {}}))

    assert _app(selection.host, "knob") == (True, False, None)
    assert _shown_cards(selection, "knob") == {"alice", "bob", "carol", "dave"}


def test_an_absent_line_hides_the_app_on_an_own_tier(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"knob": {}}, tiers={"viewer": {"lists": "own"}, "admin": {}})
    selection = _resolve(root)

    assert _shown_cards(selection, "knob") == {"carol", "dave"}
    assert _app(selection.tiers["viewer"].apps, "knob") == (False, False, None)
    assert _app(selection.host, "knob").shown


def test_an_empty_line_shows_the_app_to_nobody(tmp_path: Path) -> None:
    selection = _resolve(_repo(tmp_path, {"knob": {"shown": []}}))

    assert _shown_cards(selection, "knob") == set()
    assert not _app(selection.host, "knob").shown


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def test_an_unknown_card_name_is_refused_naming_it(tmp_path: Path) -> None:
    message = _refusal(_repo(tmp_path, {"knob": {"shown": ["alcie"]}}))

    assert "'alcie'" in message
    assert "apps.knob" in message


def test_an_unknown_user_is_refused_naming_it(tmp_path: Path) -> None:
    message = _refusal(_repo(tmp_path, {"knob": {"shown": ["user:zed@example.org"]}}))

    assert "user:zed@example.org" in message


def test_a_user_member_hitting_a_shared_card_is_refused_naming_the_card(tmp_path: Path) -> None:
    root = _repo(
        tmp_path,
        {"knob": {"shown": ["user:logbook"]}},
        web_terminals=_web_terminals(shared=["logbook"]),
        tiers={"viewer": {}, "admin": {}, "logbook": {"lists": "own"}},
    )
    message = _refusal(root)

    assert "shared card 'logbook'" in message


def test_a_shared_card_is_selected_by_its_name_only(tmp_path: Path) -> None:
    root = _repo(
        tmp_path,
        {"knob": {"shown": ["roster", "logbook"]}, "dial": {"shown": ["roster"]}},
        web_terminals=_web_terminals(shared=["logbook"]),
        tiers={"viewer": {}, "admin": {}, "logbook": {"lists": "own"}},
    )
    selection = _resolve(root)

    assert "logbook" in _shown_cards(selection, "knob")
    assert "logbook" not in _shown_cards(selection, "dial")


def test_an_equal_rank_conflict_is_refused(tmp_path: Path) -> None:
    line = {
        "shown": ["tier:admin", "tier:viewer", "carol"],
        "panel_hidden": {"carol": True, "user:carol@example.org": False},
    }
    message = _refusal(_repo(tmp_path, {"knob": line}))

    assert "app_access_conflict" in message
    assert "'carol'" in message


def test_a_card_or_user_value_overrides_a_tier_value(tmp_path: Path) -> None:
    line = {
        "shown": ["tier:admin"],
        "access": {"tier:admin": ["self"], "user:carol@example.org": ["roster"]},
        "panel_hidden": {"roster": True, "dave": False},
    }
    selection = _resolve(_repo(tmp_path, {"knob": line}))

    carol = _app(selection.cards["carol"].apps, "knob")
    dave = _app(selection.cards["dave"].apps, "knob")
    assert carol == (True, True, ("roster",))
    assert dave == (True, False, ("self",))
    assert _app(selection.tiers["admin"].apps, "knob") == (True, True, ("self",))


def test_a_key_on_a_card_the_line_does_not_show_is_refused(tmp_path: Path) -> None:
    line = {"shown": ["tier:admin"], "access": {"alice": ["self"]}}
    message = _refusal(_repo(tmp_path, {"knob": line}))

    assert "app_key_unshown" in message
    assert "'alice'" in message


def test_an_unshown_app_is_normalized(tmp_path: Path) -> None:
    line = {"shown": ["tier:admin"], "access": {"tier:admin": ["self"]}}
    selection = _resolve(_repo(tmp_path, {"knob": line}))

    assert _app(selection.cards["alice"].apps, "knob") == AppChoice(False, False, None)
    assert _app(selection.host, "knob") == (False, False, None)


def test_a_host_key_with_the_host_unshown_is_refused(tmp_path: Path) -> None:
    message = _refusal(
        _repo(tmp_path, {"knob": {"shown": ["roster"], "panel_hidden": {"host": True}}})
    )

    assert "app_key_unshown" in message


def test_an_absent_line_with_a_roster_key_loads_and_hides_every_card(tmp_path: Path) -> None:
    selection = _resolve(_repo(tmp_path, {"knob": {"panel_hidden": {"roster": True}}}))

    for card in ("alice", "bob", "carol", "dave"):
        assert _app(selection.cards[card].apps, "knob") == (True, True, None)
    assert _app(selection.host, "knob") == (True, False, None)


# ---------------------------------------------------------------------------
# The result: tier, writes, audience
# ---------------------------------------------------------------------------


def test_audience_equals_todays_per_tier_audience(tmp_path: Path) -> None:
    people = [dict(person) for person in PEOPLE]
    people[2]["access"] = ["self", "user:x@example.org"]
    root = _repo(tmp_path, {"knob": {}}, web_terminals=_web_terminals(users=people))
    host, tiers = deployment_profiles(root)
    selection = resolve_card_selection(host, tiers)

    today = _shared_cards(host)
    for tier, result in selection.tiers.items():
        expected = tuple(today.get(tier, ()))
        assert result.shared_cards == expected
        assert result.audience == ("shared" if expected else "person")
    assert selection.cards["dave"].audience == "shared"
    assert selection.cards["alice"].audience == "person"


def test_results_are_hashable_and_equal_for_equal_cards(tmp_path: Path) -> None:
    selection = _resolve(_repo(tmp_path, {"knob": {"shown": ["tier:admin", "alice"]}}))

    assert isinstance(selection.cards["carol"], EffectiveResult)
    assert selection.cards["carol"] == selection.cards["dave"] == selection.tiers["admin"]
    assert selection.cards["alice"] != selection.cards["bob"]
    assert selection.cards["bob"] == selection.tiers["viewer"]
    assert selection.cards["alice"].tier_file == "viewer"
    assert len({selection.cards[c] for c in selection.cards}) == 3


def test_a_sign_in_card_named_on_a_line_gets_its_default_tier_plus_the_app(
    tmp_path: Path,
) -> None:
    people = [dict(person) for person in PEOPLE]
    people.append({"name": "erin", "index": 4, "oidc_subject": "erin@example.org"})
    wt = _web_terminals(
        users=people,
        authorization={
            "roles": {"op": {"tier": "admin"}},
            "claims": {"claim": "groups", "map": {"ops": "op"}},
        },
    )
    assert sign_in_decides_tier(people[-1], wt)
    root = _repo(tmp_path, {"knob": {"shown": ["erin"]}, "dial": {}}, web_terminals=wt)
    selection = _resolve(root)

    erin = selection.cards["erin"]
    assert erin.tier_file == "viewer"
    assert _app(erin.apps, "knob").shown
    assert _app(erin.apps, "dial") == _app(selection.tiers["viewer"].apps, "dial")


def test_an_overlays_app_line_is_seen(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"knob": {"shown": ["host", "roster"]}})
    _write_yaml(root / "profiles" / "lab.yml", {"apps": {"knob": {"shown": ["carol"]}}})
    (root / ".env.variant").write_text("OSPREY_PROFILE_VARIANT=lab\n", encoding="utf-8")
    selection = _resolve(root)

    assert _shown_cards(selection, "knob") == {"carol"}
    assert not _app(selection.host, "knob").shown


# ---------------------------------------------------------------------------
# Web terminals disabled: the single-user rule
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "shown"),
    [
        ({"shown": []}, False),
        ({"shown": ["tier:admin"]}, False),
        ({}, True),
        ({"shown": ["host"]}, True),
    ],
)
def test_single_user_render_follows_the_host_rule(
    tmp_path: Path, line: dict[str, Any], shown: bool
) -> None:
    root = _repo(tmp_path, {"knob": line}, web_terminals={"enabled": False})
    selection = _resolve(root)

    assert _app(selection.host, "knob").shown is shown
    assert selection.cards == {}
    assert set(selection.tiers) == {"viewer", "admin"}


def test_single_user_card_members_select_nothing_and_raise_nothing(tmp_path: Path) -> None:
    line = {"shown": ["host", "alice", "user:bob"], "panel_hidden": {"alice": True}}
    root = _repo(tmp_path, {"knob": line}, web_terminals={"enabled": False})
    selection = _resolve(root)

    assert _app(selection.host, "knob") == (True, False, None)
    assert not _app(selection.tiers["viewer"].apps, "knob").shown
