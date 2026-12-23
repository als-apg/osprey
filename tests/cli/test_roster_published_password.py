"""A login's published starting password, declared on its roster entry.

The CLI half: what `osprey init`, `osprey validate`, `osprey build` and
`osprey profile card` do with `modules.web_terminals.users[].password`, and
with a profile that still spells a login password under `env.defaults`.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from osprey.cli.build_cmd import _strip_published_passwords
from osprey.cli.build_persistence import _apply_config_overrides
from osprey.cli.build_profile import resolve_build_profile
from osprey.cli.build_profile_deploy import deployment_render_groups
from osprey.cli.profile_cmd import profile as profile_group
from osprey.cli.validate_cmd import roster_lint_errors, validate
from osprey.deployment.dotenv import parse_dotenv_text
from osprey.deployment.web_terminals.auth_credentials import published_passwords
from osprey_connectors.errors import BuildProfileError
from tests._builds import init_project, strip_machine
from tests.cli._lifecycle_build import invoke_build

PROFILE = "profile.yml"
ALICE_LINE = "        password: alice\n"
SECRET = "pw-of-alice-9f3c"


@pytest.fixture(scope="module")
def materialized(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One real `demo` materialization to edit copies of, with no machine: no login is one."""
    root = init_project(tmp_path_factory.mktemp("roster-password"), "demo", "demo")
    strip_machine(root)
    return root


@pytest.fixture
def repo(materialized: Path, tmp_path: Path) -> Path:
    target = tmp_path / "demo"
    shutil.copytree(materialized, target)
    return target


def _set_alice_password(repo: Path, text: str) -> None:
    profile = repo / PROFILE
    body = profile.read_text()
    assert body.count(ALICE_LINE) == 1
    profile.write_text(body.replace(ALICE_LINE, f"        password: {text}\n"))


def _validate(repo: Path):
    return CliRunner().invoke(validate, ["--repo", str(repo)])


# --------------------------------------------------------------------------- #
# What `osprey init` writes
# --------------------------------------------------------------------------- #


def test_init_declares_the_demo_passwords_on_the_roster_and_nowhere_else(materialized: Path):
    assert published_passwords(materialized) == {
        "alice": "alice",
        "bob": "bob",
        "carol": "carol",
    }
    document = yaml.safe_load((materialized / PROFILE).read_text())
    defaults = (document.get("env") or {}).get("defaults") or {}
    assert [key for key in defaults if key.startswith("OSPREY_AUTH_PW")] == []
    for name in (".env", ".env.example"):
        path = materialized / name
        lines = path.read_text().splitlines() if path.exists() else []
        assert [line for line in lines if line.lstrip("# ").startswith("OSPREY_AUTH_PW_A")] == []


def test_init_gives_the_demo_an_env_file_that_sets_nothing(materialized: Path):
    """The demo starts as written, and `osprey up` refuses a repo with no `.env`."""
    env = materialized / ".env"
    assert env.is_file()
    assert env.stat().st_mode & 0o777 == 0o600
    assert parse_dotenv_text(env.read_text()) == {}


# --------------------------------------------------------------------------- #
# Schema: a non-string or empty value is refused
# --------------------------------------------------------------------------- #


def _lint_errors(repo: Path) -> list[str]:
    """What ``validate`` and ``build`` refuse the repo's roster for."""
    profile, root = resolve_build_profile(repo / PROFILE, None)
    return roster_lint_errors(profile, root, groups=deployment_render_groups(root))


@pytest.mark.parametrize("text", ["1234", "true", '""', "[a, b]"])
def test_an_unusable_roster_password_is_a_lint_error(repo: Path, text: str):
    _set_alice_password(repo, text)
    (error,) = _lint_errors(repo)
    assert "alice" in error
    assert "password" in error


def test_validate_refuses_an_unusable_roster_password(repo: Path):
    _set_alice_password(repo, "1234")
    result = _validate(repo)
    assert result.exit_code == 2, result.output
    assert "alice" in result.output
    assert "password" in result.output


def test_build_refuses_an_unusable_roster_password(repo: Path):
    _set_alice_password(repo, "1234")
    result = invoke_build(repo)
    assert result.exit_code == 2, result.output
    assert "password" in result.output
    assert not (repo / "build" / "config.yml").exists()


def test_a_quoted_number_is_no_lint_error(repo: Path):
    _set_alice_password(repo, '"1234"')
    assert _lint_errors(repo) == []


# --------------------------------------------------------------------------- #
# The value is a deploy input, not something a command prints
# --------------------------------------------------------------------------- #


def test_validate_never_prints_the_published_password(repo: Path):
    _set_alice_password(repo, SECRET)
    result = _validate(repo)
    assert result.exit_code == 0, result.output
    assert SECRET not in result.output
    assert "env.defaults declares" not in result.output


@pytest.mark.parametrize("flags", [[], ["--json"]])
def test_the_profile_card_never_prints_the_published_password(repo: Path, flags: list[str]):
    _set_alice_password(repo, SECRET)
    result = CliRunner().invoke(profile_group, ["card", "--repo", str(repo), *flags])
    assert result.exit_code == 0, result.output
    assert "alice" in result.output
    assert SECRET not in result.output


def test_the_config_writer_drops_the_password_from_every_roster_spelling(tmp_path: Path):
    """`config.yml` is mounted into every terminal and service container."""
    (tmp_path / "config.yml").write_text("modules:\n  web_terminals:\n    enabled: true\n")

    _apply_config_overrides(
        tmp_path,
        {
            "modules.web_terminals.users": [
                {"name": "alice", "index": 0, "password": SECRET},
                {"name": "bob", "index": 1},
            ],
        },
    )

    written = (tmp_path / "config.yml").read_text()
    assert SECRET not in written
    users = yaml.safe_load(written)["modules"]["web_terminals"]["users"]
    assert users == [{"name": "alice", "index": 0}, {"name": "bob", "index": 1}]


# --------------------------------------------------------------------------- #
# A profile that still spells a login password under env.defaults
# --------------------------------------------------------------------------- #

REFUSAL = "env.defaults declares OSPREY_AUTH_PW_ALICE"


def _add_retired_default(repo: Path) -> None:
    profile = repo / PROFILE
    document = yaml.safe_load(profile.read_text())
    assert "defaults" not in (document.get("env") or {}), "the demo declares no env.defaults"
    profile.write_text(
        profile.read_text()
        + "\nenv:\n  defaults:\n    OSPREY_AUTH_PW_ALICE: from-an-older-preset\n"
        if "env" not in document
        else profile.read_text().replace(
            "\nenv:\n", "\nenv:\n  defaults:\n    OSPREY_AUTH_PW_ALICE: from-an-older-preset\n", 1
        )
    )
    reread = yaml.safe_load(profile.read_text())
    assert reread["env"]["defaults"] == {"OSPREY_AUTH_PW_ALICE": "from-an-older-preset"}


def test_validate_refuses_a_password_under_env_defaults(repo: Path):
    _add_retired_default(repo)
    result = _validate(repo)
    assert result.exit_code == 2, result.output
    flat = " ".join(result.output.split())
    assert flat.count(REFUSAL) == 1
    assert "`password:`" in flat
    assert "osprey init . --revalidate" in flat
    assert "from-an-older-preset" not in result.output


def test_build_refuses_a_password_under_env_defaults(repo: Path):
    _add_retired_default(repo)
    result = invoke_build(repo)
    assert result.exit_code == 2, result.output
    flat = " ".join(result.output.split())
    assert REFUSAL in flat
    assert "osprey init . --revalidate" in flat
    assert "from-an-older-preset" not in result.output
    assert not (repo / "build" / "config.yml").exists()


# --------------------------------------------------------------------------- #
# The profile copies an image is built from
# --------------------------------------------------------------------------- #


def test_an_image_context_carries_no_roster_password_in_any_profile_file(tmp_path: Path):
    """The root profile, a variant overlay this host does not select and a
    login file, in each spelling of the roster; a file with nothing to drop is
    not rewritten."""
    (tmp_path / "profiles").mkdir()
    (tmp_path / "tiers").mkdir()
    root = tmp_path / "profile.yml"
    root.write_text(
        "name: demo\n"
        "config:\n"
        "  # the people\n"
        "  modules.web_terminals:\n"
        "    users:\n"
        "      - name: alice\n"
        "        index: 0\n"
        f"        password: {SECRET}\n"
        "      - {name: bob, index: 1}\n"
    )
    overlay = tmp_path / "profiles" / "sso.yml"
    overlay.write_text(
        "config:\n"
        "  modules.web_terminals.users:\n"
        f"    - {{name: alice, index: 0, password: {SECRET}}}\n"
    )
    tier = tmp_path / "tiers" / "admin.yml"
    tier.write_text(
        "config:\n"
        "  modules:\n"
        "    web_terminals:\n"
        "      users:\n"
        f"        - {{name: carol, index: 2, password: {SECRET}}}\n"
    )
    untouched = tmp_path / "tiers" / "readonly.yml"
    untouched_text = "config:\n    odd_indent:   {password: not-a-roster-entry}   # kept\n"
    untouched.write_text(untouched_text)

    _strip_published_passwords(tmp_path)

    for path in (root, overlay, tier):
        assert SECRET not in path.read_text(), path.name
    assert "# the people" in root.read_text()
    users = yaml.safe_load(root.read_text())["config"]["modules.web_terminals"]["users"]
    assert users == [{"name": "alice", "index": 0}, {"name": "bob", "index": 1}]
    assert untouched.read_text() == untouched_text


def test_an_image_context_profile_keeps_every_byte_but_the_password(tmp_path: Path):
    """A profile may repeat a key, which the build reads as its last value; a
    YAML writer would refuse or drop one. Only the key and its value go."""
    profile = tmp_path / "profile.yml"
    profile.write_text(
        "name: demo\n"
        "agent_record: {backend: embedded}\n"
        "config:\n"
        "  modules.web_terminals:\n"
        "    users:\n"
        "      - name: alice   # first\n"
        f"        password: {SECRET}\n"
        "        index: 0\n"
        f"      - password: '{SECRET}'\n"
        "        name: bob\n"
        f"      - {{name: carol, password: {SECRET}, index: 2}}\n"
        f'      - {{name: dave, index: 3, password: "{SECRET}"}}\n'
        "agent_record: {backend: clickhouse}\n"
    )

    _strip_published_passwords(tmp_path)

    assert profile.read_text() == (
        "name: demo\n"
        "agent_record: {backend: embedded}\n"
        "config:\n"
        "  modules.web_terminals:\n"
        "    users:\n"
        "      - name: alice   # first\n"
        "        index: 0\n"
        "      - name: bob\n"
        "      - {name: carol, index: 2}\n"
        "      - {name: dave, index: 3}\n"
        "agent_record: {backend: clickhouse}\n"
    )


@pytest.mark.parametrize(
    "body",
    [
        pytest.param("config: {password: [unclosed\n", id="not-yaml"),
        pytest.param(
            f"base: &entry {{name: alice, index: 0, password: {SECRET}}}\n"
            "config:\n  modules.web_terminals.users:\n    - *entry\n",
            id="through-an-alias",
        ),
    ],
)
def test_a_profile_copy_that_cannot_be_cleared_fails_the_build(tmp_path: Path, body: str):
    (tmp_path / "profile.yml").write_text(body)

    with pytest.raises(BuildProfileError, match="profile.yml: the copy an image is built from"):
        _strip_published_passwords(tmp_path)
