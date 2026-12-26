"""The guided entry about the logins the build refuses the raw terminal on.

The build is the judge: a real build of each deployment says whether it refuses the
terminal, and the entry lists a place exactly then. 2026.11.1 built every one of them,
since each profile closes the doors that release refused on such a login.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.cli.build_profile_merge import resolve_profile_document
from osprey.cli.profile_conventions import SETUP_PATCH_TOOL
from osprey.deployment.web_terminals.lint import profile_config_errors
from osprey.upgrade.stamp import (
    DEPLOYMENT_ENTRIES,
    current_deployment_format,
    write_deployment_stamp,
)
from osprey_facility.ledger import load_entry_function, load_ledger, verify_examples
from tests.cli._lifecycle_build import invoke_build
from tests.upgrade.entry_steps import git_repository, write_file, write_files

ENTRY = DEPLOYMENT_ENTRIES / "052-raw-terminal-on-open-login"
GUIDE = (ENTRY / "guide.md").read_text(encoding="utf-8")

remaining = load_entry_function(ENTRY / "check.py", "remaining")

KEY = "web.terminal"
WEB = "modules.web_terminals"
ON, OFF = {KEY: True}, {KEY: False}

#: The answers of the guide: the login file of the administrators, and of a listed login.
ADMINS, LOGIN = (
    yaml.safe_load(block)["config"]
    for block in re.findall(r"^ *```yaml\n(.*?)^ *```", GUIDE, re.DOTALL | re.MULTILINE)
)

#: Two people: one card with a login of its own, one on the default login.
BOB = {"name": "bob", "index": 0, "tier": "ops"}
EVE = {"name": "eve", "index": 1}
ANY = {"access": "any"}
DISPATCH = {"triggers": "tutorial_triggers.yml", "tier": "night"}

Files = dict[str, Any]


def _profile(
    config: dict[str, Any],
    *users: dict[str, Any],
    method: str = "password",
    web: dict[str, Any] | None = None,
    **keys: Any,
) -> dict[str, Any]:
    """A profile whose logins hold no other door than the terminal."""
    terminals = {
        "enabled": True,
        "image_source": "local",
        "default_tier": "everyone",
        "auth": {"method": method, "allow_insecure_http": True},
        "users": list(users or (BOB, EVE)),
        **(web or {}),
    }
    return {
        "name": "Demo",
        "project_name": "demo",
        "extends": "hello-world",
        "provider": "anthropic",
        "model": "claude-haiku-4-5",
        **keys,
        "config": {
            "claude_code.permissions.deny": [SETUP_PATCH_TOOL],
            "web.config_panel.enabled": False,
            WEB: terminals,
            **config,
        },
    }


def _login(config: Any = None, **keys: Any) -> dict[str, Any]:
    return {"name": "x", **keys, **({"config": config} if config else {})}


def _lay(root: Path, profile: dict[str, Any], **logins: Any) -> None:
    """Write *profile* and its logins, each by the ``config`` it states."""
    files = {"everyone": {}, "ops": {}, "night": {}, "admin": {}, **logins}
    documents = {"profile.yml": profile, **{f"tiers/{n}.yml": _login(c) for n, c in files.items()}}
    write_files(root, {rel: yaml.safe_dump(d, sort_keys=False) for rel, d in documents.items()})


def _refusal(root: Path, log: pytest.LogCaptureFixture) -> str:
    """What a real build of *root*, stamped as upgraded, refuses; empty when it builds."""
    write_deployment_stamp(root, current_deployment_format())
    log.clear()
    result = invoke_build(root)
    return " ".join(f"{result.output} {log.text}".split()) if result.exit_code else ""


def _refused(root: Path, log: pytest.LogCaptureFixture) -> bool:
    """Whether the build refuses *root*, which it may do for the raw terminal alone."""
    said = _refusal(root, log)
    assert not said or re.search(rf"holds the raw terminal\.|enables {KEY}: a headless", said), said
    return bool(said)


def _places(root: Path) -> set[str]:
    return {line.split("`")[1] for line in remaining(root)}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    path = tmp_path / "demo"
    path.mkdir()
    return path


def test_the_entry_and_its_examples_hold() -> None:
    entries, problems = load_ledger(DEPLOYMENT_ENTRIES, "deployment")
    assert problems == []
    [entry] = [entry for entry in entries if entry.path == ENTRY]
    assert (entry.format, entry.kind) == (52, "guided")
    assert verify_examples(entry) == []


# --- what the build refuses ---------------------------------------------------

PROFILE, OPS, EVERYONE, NIGHT = (
    "profile.yml",
    "tiers/ops.yml",
    "tiers/everyone.yml",
    "tiers/night.yml",
)
SHARED = {**BOB, **ANY}
ROLE = {"name": "bob", "index": 0, "role": "shift", **ANY}
ROLES = {"authorization": {"roles": {"shift": {"tier": "ops"}}}}
OIDC = {
    "external_origin": "https://demo.example.org",
    "history_origin": "https://demo.example.org:8443",
    "auth": {
        "method": "oidc",
        "allow_insecure_http": True,
        "oidc": {"issuer": "https://login.example.org", "claim": "email"},
    },
}

#: The profile, its logins, and the file to change, if any.
CASES: dict[str, tuple[dict[str, Any], dict[str, Any], str | None]] = {
    "card-own": (_profile(OFF), {"ops": ON}, None),
    "card-self": (_profile(OFF, {**BOB, "access": ["self"]}), {"ops": ON}, None),
    "card-any": (_profile(OFF, SHARED), {"ops": ON}, OPS),
    "card-roster": (_profile(OFF, {**BOB, "access": ["self", "roster"]}), {"ops": ON}, OPS),
    "card-user": (_profile(OFF, {**BOB, "access": ["user:e@x.org"]}, web=OIDC), {"ops": ON}, OPS),
    "card-domain": (
        _profile(OFF, {**BOB, "access": ["domain:x.org"]}, web=OIDC),
        {"ops": ON},
        OPS,
    ),
    "card-of-a-role": (_profile(OFF, ROLE, web=ROLES), {"ops": ON}, OPS),
    "card-on-the-default": (_profile(ON, {**EVE, **ANY}), {}, PROFILE),
    "card-other-login": (_profile(OFF, SHARED), {"admin": ON}, None),
    "no-sign-in": (_profile(OFF, SHARED, method="token"), {"ops": ON}, None),
    "open-to-all": (_profile(ON, SHARED, method="none"), {}, None),
    "profile-on": (_profile(ON, SHARED), {}, PROFILE),
    "profile-on-login-off": (_profile(ON, SHARED), {"ops": {"web": {"terminal": False}}}, None),
    "profile-nested": (_profile({"web": {"terminal": True}, **OFF}, SHARED), {}, None),
    "login-spells-it-twice": (
        _profile(OFF, SHARED),
        {"ops": {**OFF, "web": {"terminal": True}}},
        OPS,
    ),
    "login-null": (_profile(ON, SHARED), {"ops": {KEY: None}}, OPS),
    "word-on": (_profile({KEY: "yes"}, SHARED), {}, PROFILE),
    "word-off": (_profile({KEY: "Off"}, SHARED), {}, None),
    "preset": (_profile({}, SHARED), {}, PROFILE),
    "preset-login-off": (_profile({}, SHARED), {"ops": OFF}, None),
    "preset-nested-off": (_profile({"web": {"terminal": False}}, SHARED), {}, PROFILE),
    "preset-own-cards": (_profile({}), {}, None),
    "default": (_profile(OFF), {"everyone": ON}, EVERYONE),
    "default-no-sign-in": (_profile(OFF, method="none"), {"everyone": ON}, EVERYONE),
    "default-as-the-profile": (_profile(ON), {"everyone": ON}, None),
    "dispatch": (_profile(OFF, dispatch=DISPATCH), {"night": ON}, NIGHT),
    "dispatch-no-sign-in": (
        _profile(OFF, method="none", dispatch=DISPATCH),
        {"night": ON},
        NIGHT,
    ),
    "dispatch-profile-on": (_profile(ON, dispatch=DISPATCH), {}, PROFILE),
    "dispatch-preset": (_profile({}, dispatch=DISPATCH), {}, PROFILE),
    "dispatch-login-off": (_profile(ON, dispatch=DISPATCH), {"night": OFF}, None),
    "dispatch-word": (_profile(OFF, dispatch=DISPATCH), {"night": {KEY: "on"}}, None),
    "dispatch-last-spelling": (
        _profile(OFF, dispatch=DISPATCH),
        {"night": {**OFF, "web": {"terminal": True}}},
        NIGHT,
    ),
    "dispatch-first-spelling": (
        _profile(OFF, dispatch=DISPATCH),
        {"night": {"web": {"terminal": True}, **OFF}},
        None,
    ),
    "dispatch-no-login": (
        _profile(ON, dispatch={"triggers": "tutorial_triggers.yml"}),
        {},
        None,
    ),
    "named-by-shared": (_profile(OFF, EVE, web={"shared": ["ops"]}), {"ops": ON}, None),
}


@pytest.mark.parametrize(("profile", "logins", "place"), CASES.values(), ids=CASES)
def test_a_place_is_listed_when_the_build_refuses_it(
    root: Path,
    caplog: pytest.LogCaptureFixture,
    profile: dict[str, Any],
    logins: dict[str, Any],
    place: str | None,
) -> None:
    _lay(root, profile, **logins)
    assert _places(root) == ({place} if place else set())
    assert _refused(root, caplog) == bool(place)


@pytest.mark.parametrize("member", ["bob", "eve"])
def test_a_card_named_in_access_opens_it_unless_it_is_the_card_itself(
    root: Path, caplog: pytest.LogCaptureFixture, member: str
) -> None:
    _lay(root, _profile(OFF, {**BOB, "access": [member]}, EVE), ops=ON)
    assert bool(remaining(root)) == _refused(root, caplog) == (member == "eve")


@pytest.mark.parametrize("variant", ["night-shift", "quiet"])
def test_each_build_is_judged_with_its_overlay(
    root: Path, caplog: pytest.LogCaptureFixture, variant: str
) -> None:
    _lay(root, _profile(OFF, SHARED))
    write_file(root, "profiles/night-shift.yml", yaml.safe_dump({"config": ON}))
    write_file(root, "profiles/quiet.yml", "name: Quiet\n")
    write_file(root, ".env.variant", f"OSPREY_PROFILE_VARIANT={variant}\n")
    assert remaining(root) == [
        "`profiles/night-shift.yml` line 2 turns `web.terminal` on for the login `ops`, which "
        "others may open through the card `bob`, in the build of `profiles/night-shift.yml`."
    ]
    assert _refused(root, caplog) == (variant == "night-shift")


def test_a_login_with_lists_of_its_own_takes_the_value_of_the_profile(
    root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _lay(root, _profile(ON, SHARED))
    write_file(root, OPS, yaml.safe_dump(_login(lists="own")))
    assert _places(root) == {PROFILE}
    assert _refused(root, caplog)


# --- the answers of the guide --------------------------------------------------


@pytest.mark.parametrize("answer", ["nobody", "administrators", "every-other-login"])
@pytest.mark.parametrize("name", ["card-any", "profile-on", "preset", "default", "dispatch-preset"])
def test_each_answer_ends_the_list(
    root: Path, caplog: pytest.LogCaptureFixture, name: str, answer: str
) -> None:
    profile, logins, _ = CASES[name]
    config = {key: value for key, value in profile["config"].items() if key != KEY}
    if answer == "every-other-login":
        _lay(root, profile, **logins)
        [line] = remaining(root)
        logins = {**logins, line.partition("the login `")[2].partition("`")[0]: LOGIN}
    else:
        logins = {"admin": ADMINS} if answer == "administrators" else {}
        profile = {**profile, "config": {**config, **OFF}}
    _lay(root, profile, **logins)
    assert remaining(root) == []
    assert not _refused(root, caplog)


def test_the_dispatch_login_of_hello_world_needs_the_admin_key_off_too(
    root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The one line of the guide about another key than the entry's."""
    profile = _profile(OFF, dispatch=DISPATCH)
    del profile["config"]["web.config_panel.enabled"]
    _lay(root, profile)
    assert "enables web.config_panel.enabled: a headless run" in _refusal(root, caplog)
    assert "write `web.config_panel.enabled: false`" in " ".join(GUIDE.split())


# --- the presets ---------------------------------------------------------------


@pytest.mark.parametrize("preset", ["demo", "hello-world"])
def test_the_entry_knows_what_each_preset_states(root: Path, preset: str) -> None:
    write_file(root, "profile.yml", f"extends: {preset}\n")
    profile = root / "profile.yml"
    raw = resolve_profile_document({"extends": preset}, profile, warn=False).raw
    known = remaining.__globals__["_PRESETS"][preset]
    assert known["config"][KEY] is raw["config"][KEY]
    assert known.get("dispatch", {}).get("tier") == (raw.get("dispatch") or {}).get("tier")
    web, stated = known["config"].get(WEB, {}), raw["config"].get(WEB, {})
    for key in ("enabled", "default_tier", "shared", "authorization"):
        assert web.get(key) == stated.get(key)
    assert web.get("auth", {}).get("method") == stated.get("auth", {}).get("method")
    assert not any("access" in user for user in stated.get("users", ()))


@pytest.mark.parametrize("config", [ON, {}], ids=["stated", "unstated"])
def test_a_card_added_to_the_demo_preset(root: Path, config: dict[str, Any]) -> None:
    users = [{"name": "erin", "index": 5, "tier": "ops", **ANY}]
    profile = {"extends": "demo", "config": {**config, WEB: {"users": users}}}
    _lay(root, profile, readonly={}, readwrite={})
    raw = resolve_profile_document(dict(profile), root / "profile.yml", warn=False).raw
    errors = profile_config_errors(raw["config"], profile_root=root)
    assert any("the raw terminal" in error for error in errors) == bool(config)
    assert _places(root) == ({PROFILE} if config else set())


# --- where the key and the roster stand -----------------------------------------


def test_a_base_is_the_place_when_it_states_the_key(root: Path) -> None:
    _lay(root, {"extends": "site/base.yml", "config": {f"{WEB}.users": [SHARED]}})
    web = {"enabled": True, "default_tier": "everyone", "auth": {"method": "oidc"}}
    write_file(root, "site/base.yml", yaml.safe_dump({"config": {**ON, WEB: web}}))
    [line] = remaining(root)
    assert line.startswith("`site/base.yml` line 7 turns `web.terminal` on for the login `ops`")


def test_a_preset_below_a_base_is_answered_in_the_profile(root: Path) -> None:
    profile = {**_profile({}, SHARED), "extends": "site/base.yml"}
    _lay(root, profile)
    write_file(root, "site/base.yml", "extends: hello-world\n")
    [line] = remaining(root)
    assert line.startswith("`site/base.yml` line 1 extends `hello-world`, and that preset now")
    assert line.endswith("state `web.terminal: false` under `config:` in `profile.yml`.")
    profile["config"].update(OFF)
    _lay(root, profile)
    assert remaining(root) == []


def test_a_shared_login_the_profile_excludes_is_no_longer_sealed(root: Path) -> None:
    _lay(
        root,
        {**_profile(OFF, SHARED), "extends": "base.yml"}
        | {"exclude": {"config": {f"{WEB}.shared": ["ops"]}}},
        ops=ON,
    )
    write_file(root, "base.yml", yaml.safe_dump({"config": {f"{WEB}.shared": ["ops"]}}))
    assert _places(root) == {OPS}


def test_two_cards_of_one_login_are_one_line(root: Path) -> None:
    _lay(root, _profile(ON, SHARED, {**EVE, "tier": "ops", **ANY}))
    [line] = remaining(root)
    assert line.endswith("which others may open through the cards `bob` and `eve`.")


def test_a_login_without_a_file_or_a_profile_is_no_work(root: Path) -> None:
    _lay(root, _profile(ON, SHARED))
    (root / OPS).unlink()
    assert remaining(root) == []
    (root / PROFILE).unlink()
    assert remaining(root) == []


# --- files the entry cannot judge -------------------------------------------------


@pytest.mark.parametrize("base", ["gone.yml", "profile.yml", "[a, b]", "../site/gone.yml"])
def test_a_base_that_is_not_here_is_named(root: Path, base: str) -> None:
    write_file(root, PROFILE, f"name: x\nextends: {base}\n")
    [line] = remaining(root)
    assert line == (
        "`profile.yml` line 2 extends a base that is not here, and it may state `web.terminal` "
        "or who opens a login: put the base in place first."
    )


def test_a_base_of_another_repository_is_named_by_its_path(root: Path) -> None:
    git_repository(root.parent / "site")
    _lay(root, {**_profile({}, SHARED), "extends": "../site/base.yml"})
    write_file(root.parent, "site/base.yml", yaml.safe_dump({"config": ON}))
    assert _places(root) == {"../site/base.yml"}


FAULTS = {
    "no-yaml": b"x: [\n",
    "no-utf8": "x: Zürich\n".encode("latin-1"),
    "no-date": b"x: 2026-13-45\n",
    "holds-itself": b"x: &x {again: *x}\n",
}
HOLDS = "names `terminal`, and the file cannot be read: repair the file first."


def _break(path: Path, fault: bytes) -> None:
    path.write_bytes(path.read_bytes() + fault)


@pytest.mark.parametrize("fault", FAULTS.values(), ids=FAULTS)
def test_an_unreadable_login_is_named_when_others_open_it(root: Path, fault: bytes) -> None:
    _lay(root, _profile(OFF, SHARED), ops=ON, admin=ON)
    _break(root / OPS, fault)
    _break(root / "tiers/admin.yml", fault)
    assert remaining(root) == [f"`tiers/ops.yml` line 3 {HOLDS}"]


@pytest.mark.parametrize("fault", FAULTS.values(), ids=FAULTS)
def test_an_unreadable_login_that_does_not_name_the_key_takes_the_profile_s(
    root: Path, fault: bytes
) -> None:
    _lay(root, _profile(ON, SHARED))
    _break(root / OPS, fault + b"# web.terminal: false\n")
    assert _places(root) == {PROFILE}


@pytest.mark.parametrize("fault", FAULTS.values(), ids=FAULTS)
@pytest.mark.parametrize("on", [True, False])
def test_an_unreadable_overlay_is_named_when_a_file_turns_the_terminal_on(
    root: Path, fault: bytes, on: bool
) -> None:
    _lay(root, _profile(OFF, BOB), admin=ON if on else {})
    path = write_file(root, "profiles/lab.yml", f"config:\n  {WEB}.users: []\n")
    _break(path, fault)
    named = "names `web_terminals`, and the file cannot be read: repair the file first."
    assert remaining(root) == ([f"`profiles/lab.yml` line 2 {named}"] if on else [])


@pytest.mark.parametrize(
    ("config", "said"),
    [
        ({KEY: [True]}, "web.terminal"),
        ({"web": [ON]}, "web"),
        ({f"{WEB}.users": {"bob": SHARED}}, f"{WEB}.users"),
        ({f"{WEB}.users": [[SHARED]]}, f"{WEB}.users"),
        ({f"{WEB}.users": [{**SHARED, "access": {"any": None}}]}, f"{WEB}.users.access"),
        ({f"{WEB}.auth": [{"method": "oidc"}]}, f"{WEB}.auth"),
        ({f"{WEB}.default_tier": ["ops"]}, f"{WEB}.default_tier"),
        ([ON], "config"),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_a_value_of_the_wrong_shape_is_named(root: Path, config: Any, said: str) -> None:
    _lay(root, {"name": "x", "config": config}, admin=ON)
    [line] = remaining(root)
    assert re.fullmatch(
        rf"`profile.yml` line \d+ states `{re.escape(said)}` in a form that cannot be read: "
        r"repair the file first\.",
        line,
    )
