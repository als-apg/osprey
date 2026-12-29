"""Terminal-secret provisioning through the ``osprey users`` verbs.

A per-user web-terminal secret is what lets a terminal refuse every request that
did not come through nginx. It lives in the deploy ``.env`` — not ``.env.auth``,
which only the auth sidecar mounts — so the roster verbs that make a user's
terminal real (``seed``, ``env``) must establish it, and the verbs that take a
user away (``remove``, ``prune``) must take it with them: the engines' own purge
reaches ``.env.auth`` alone, so without this a re-added same-name user would
inherit a value their predecessor still knows.

The lifecycle engines themselves are stubbed here. What is under test is the
CLI's own half — which file it writes, when relative to the engine, and what an
operator is told when it cannot — not the container work those engines do, which
``tests/cli/test_users_group.py`` covers.
"""

from __future__ import annotations

import os
import textwrap
from pathlib import Path

import pytest
import yaml

from osprey.cli.users_cmd import users
from osprey.deployment.web_terminals import auth_credentials, lifecycle, seeding
from osprey.deployment.web_terminals.auth_credentials import TERMINAL_SECRET_VAR_PREFIX
from osprey_connectors.dotenv import ENV_LOCAL_FILENAME, parse_dotenv_file

ALICE_SECRET = f"{TERMINAL_SECRET_VAR_PREFIX}ALICE"
BOB_SECRET = f"{TERMINAL_SECRET_VAR_PREFIX}BOB"

#: A rendered ``build/config.yml`` for a two-user multi-user deployment. Carries
#: the provider credential the ``env`` verb renders from, so one config serves
#: every verb here.
RENDERED_CONFIG = textwrap.dedent(
    """
    project_name: demo-project
    facility:
      prefix: dls
    system:
      timezone: UTC
    llm:
      provider: cborg
      api_key_env_var: CBORG_API_KEY
    modules:
      web_terminals:
        enabled: true
        image_source: local
        nginx_port: 8080
        users:
          - name: alice
            index: 0
          - name: bob
            index: 1
    """
)

#: The same deployment run through a gateway provider whose endpoint is named
#: by a variable rather than spelled out in the catalog entry.
RENDERED_CONFIG_GATEWAY = RENDERED_CONFIG.replace(
    "llm:\n  provider: cborg\n  api_key_env_var: CBORG_API_KEY\n",
    "api:\n"
    "  providers:\n"
    "    als-apg:\n"
    "      base_url: ${ALS_APG_BASE_URL}\n"
    "llm:\n"
    "  provider: als-apg\n"
    "  api_key_env_var: ALS_APG_API_KEY\n"
    "claude_code:\n"
    "  provider: als-apg\n",
)

#: The same deployment after bob has been hand-edited off the roster — what
#: ``prune`` sees when it goes looking for orphans.
RENDERED_CONFIG_ALICE_ONLY = RENDERED_CONFIG.replace("      - name: bob\n        index: 1\n", "")

PROFILE_WITH_ROSTER = textwrap.dedent(
    """
    preset: demo
    config:
      modules.web_terminals:
        enabled: true
        users:
          - name: alice
            index: 0
          - name: bob
            index: 1
    """
)


def _make_repo(tmp_path: Path, rendered: str = RENDERED_CONFIG) -> Path:
    """A deployment repo the verbs can resolve: ``profile.yml`` + rendered build."""
    repo_root = tmp_path / "repo"
    (repo_root / "build").mkdir(parents=True)
    (repo_root / "profile.yml").write_text(PROFILE_WITH_ROSTER, encoding="utf-8")
    (repo_root / "build" / "config.yml").write_text(rendered, encoding="utf-8")
    return repo_root.resolve()


@pytest.fixture
def repo_root(tmp_path, monkeypatch):
    root = _make_repo(tmp_path)
    monkeypatch.chdir(root)
    return root


@pytest.fixture
def stub_engines(monkeypatch):
    """Replace the container-touching engines with recorders.

    Patched on the real modules rather than by shadowing the package, because
    the verbs import them inside their own bodies: the attribute lookup happens
    at call time, so the stub is what the command receives.
    """
    calls: dict[str, list] = {"decommission_user": [], "prune_users": [], "seed_web_terminals": []}

    def _record(name):
        def _call(*args, **kwargs):
            calls[name].append((args, kwargs))

        return _call

    monkeypatch.setattr(lifecycle, "decommission_user", _record("decommission_user"))
    monkeypatch.setattr(lifecycle, "prune_users", _record("prune_users"))
    monkeypatch.setattr(seeding, "seed_web_terminals", _record("seed_web_terminals"))
    return calls


def read_env(repo_root: Path) -> dict[str, str]:
    path = repo_root / ENV_LOCAL_FILENAME
    return parse_dotenv_file(path) if path.is_file() else {}


class TestSeedMintsTerminalSecrets:
    """``osprey users seed`` prepares a workspace; a workspace needs a front door."""

    @pytest.mark.usefixtures("stub_engines")
    def test_seeding_mints_a_secret_for_every_roster_user(self, runner, repo_root):
        result = runner.invoke(users, ["seed"])

        assert result.exit_code == 0
        stored = read_env(repo_root)
        assert stored[ALICE_SECRET]
        assert stored[BOB_SECRET]
        assert stored[ALICE_SECRET] != stored[BOB_SECRET]

    @pytest.mark.usefixtures("stub_engines")
    def test_seeding_one_user_still_provisions_the_whole_roster(self, runner, repo_root):
        """The mint is idempotent, and a secret missing for somebody else is a gap
        `osprey up` refuses on either way — so narrowing it would only defer that."""
        result = runner.invoke(users, ["seed", "alice"])

        assert result.exit_code == 0
        assert BOB_SECRET in read_env(repo_root)

    def test_the_mint_runs_before_the_seeding_engine(self, runner, repo_root, monkeypatch):
        """A workspace must never be prepared for a terminal nothing can reach."""
        seen: list[bool] = []

        def _seed(*_args, **_kwargs):
            seen.append(ALICE_SECRET in read_env(repo_root))

        monkeypatch.setattr(seeding, "seed_web_terminals", _seed)

        result = runner.invoke(users, ["seed"])

        assert result.exit_code == 0
        assert seen == [True]

    @pytest.mark.usefixtures("stub_engines")
    def test_reseeding_never_rotates_an_established_secret(self, runner, repo_root):
        runner.invoke(users, ["seed"])
        before = read_env(repo_root)

        result = runner.invoke(users, ["seed"])

        assert result.exit_code == 0
        assert read_env(repo_root) == before

    @pytest.mark.usefixtures("stub_engines")
    def test_an_operators_own_secret_survives_a_seed(self, runner, repo_root):
        (repo_root / ENV_LOCAL_FILENAME).write_text(
            f"{ALICE_SECRET}=set-by-hand\n", encoding="utf-8"
        )

        result = runner.invoke(users, ["seed"])

        assert result.exit_code == 0
        assert read_env(repo_root)[ALICE_SECRET] == "set-by-hand"


class TestEnvMintsTerminalSecrets:
    """``osprey users env`` renders the file the terminals run with."""

    def test_rendering_mints_the_missing_secrets(self, runner, repo_root):
        (repo_root / ENV_LOCAL_FILENAME).write_text("CBORG_API_KEY=llm-secret\n", encoding="utf-8")

        result = runner.invoke(users, ["env"])

        assert result.exit_code == 0
        stored = read_env(repo_root)
        assert stored[ALICE_SECRET]
        assert stored[BOB_SECRET]

    def test_stdout_stays_a_pure_dotenv_document(self, runner, repo_root):
        """In the default mode stdout IS the rendered file, so the mint's promoted
        fact goes to stderr — one line of prose there would corrupt a redirect."""
        (repo_root / ENV_LOCAL_FILENAME).write_text("CBORG_API_KEY=llm-secret\n", encoding="utf-8")

        result = runner.invoke(users, ["env"])

        assert result.exit_code == 0
        assert "Provisioned" not in result.stdout
        for line in result.stdout.splitlines():
            assert not line or line.startswith("#") or "=" in line

    def test_a_terminal_secret_never_reaches_the_rendered_env_users(self, runner, repo_root):
        """Every per-user container is handed this file WHOLE, so a secret in it
        would give each user every other user's front-door key."""
        (repo_root / ENV_LOCAL_FILENAME).write_text("CBORG_API_KEY=llm-secret\n", encoding="utf-8")

        result = runner.invoke(users, ["env"])

        assert result.exit_code == 0
        assert TERMINAL_SECRET_VAR_PREFIX not in result.stdout
        for value in read_env(repo_root).values():
            assert value not in result.stdout or value == "llm-secret"

    def test_the_gateway_endpoint_reaches_the_rendered_file(self, runner, tmp_path, monkeypatch):
        """This verb and `osprey up` render one subset, so the variable a
        gateway provider reads its URL from crosses on this route too."""
        root = _make_repo(tmp_path, RENDERED_CONFIG_GATEWAY)
        monkeypatch.chdir(root)
        (root / ENV_LOCAL_FILENAME).write_text(
            "ALS_APG_API_KEY=llm-secret\nALS_APG_BASE_URL=https://gw.test/v1\n",
            encoding="utf-8",
        )

        result = runner.invoke(users, ["env"])

        assert result.exit_code == 0
        assert "ALS_APG_BASE_URL=https://gw.test/v1" in result.stdout


class TestRemovePurgesTheDepartedSecret:
    """The engines' own purge reaches ``.env.auth`` only."""

    @pytest.mark.usefixtures("stub_engines")
    def test_the_removed_users_secret_is_dropped_from_the_deploy_env(self, runner, repo_root):
        runner.invoke(users, ["seed"])
        bob_before = read_env(repo_root)[BOB_SECRET]

        result = runner.invoke(users, ["remove", "alice", "--yes"])

        assert result.exit_code == 0
        stored = read_env(repo_root)
        assert ALICE_SECRET not in stored
        assert stored[BOB_SECRET] == bob_before

    @pytest.mark.usefixtures("stub_engines")
    def test_a_re_added_user_does_not_inherit_the_previous_holders_secret(self, runner, repo_root):
        runner.invoke(users, ["seed"])
        original = read_env(repo_root)[ALICE_SECRET]
        runner.invoke(users, ["remove", "alice", "--yes"])

        result = runner.invoke(users, ["seed"])

        assert result.exit_code == 0
        assert read_env(repo_root)[ALICE_SECRET] != original

    def test_an_engine_that_refuses_leaves_the_secret_in_place(
        self, runner, repo_root, monkeypatch
    ):
        """The engine owns the typed confirmation, so the purge must sit after it:
        a declined gate has to leave the deployment exactly as it was."""
        runner.invoke(users, ["seed"])

        def _refuse(*_args, **_kwargs):
            raise RuntimeError("declined")

        monkeypatch.setattr(lifecycle, "decommission_user", _refuse)

        result = runner.invoke(users, ["remove", "alice"])

        assert result.exit_code != 0
        assert ALICE_SECRET in read_env(repo_root)

    @pytest.mark.usefixtures("repo_root", "stub_engines")
    def test_an_unwritable_env_warns_and_names_the_variable(self, runner, monkeypatch):
        """Everything else about the removal already succeeded, so this cannot
        abort the verb — it has to say what is left over and how to finish it."""
        runner.invoke(users, ["seed"])

        def _fail(*_args, **_kwargs):
            raise OSError("read-only file system")

        monkeypatch.setattr(auth_credentials, "purge_terminal_secret", _fail)

        result = runner.invoke(users, ["remove", "alice", "--yes"])

        assert result.exit_code == 0, result.output
        assert ALICE_SECRET in result.output
        assert "read-only file system" in result.output

    @pytest.mark.usefixtures("stub_engines")
    def test_a_secret_shared_with_a_surviving_user_is_left_alone(
        self, runner, tmp_path, monkeypatch
    ):
        """`alice-b` and `alice_b` key one variable. Such a roster can never be
        minted for — the mint refuses it — so this only fires on a hand-placed
        value, but deleting it would lock out a user who is still on the roster:
        worse than the stale value it would clean up."""
        colliding = yaml.safe_load(RENDERED_CONFIG)
        colliding["modules"]["web_terminals"]["users"] = [
            {"name": "alice-b", "index": 0},
            {"name": "alice_b", "index": 1},
        ]
        root = _make_repo(tmp_path, yaml.safe_dump(colliding))
        monkeypatch.chdir(root)
        shared = f"{TERMINAL_SECRET_VAR_PREFIX}ALICE_B"
        (root / ENV_LOCAL_FILENAME).write_text(f"{shared}=set-by-hand\n", encoding="utf-8")

        result = runner.invoke(users, ["remove", "alice-b", "--yes"])

        assert result.exit_code == 0, result.output
        assert read_env(root)[shared] == "set-by-hand"
        assert "alice_b" in result.output


class TestPrunePurgesOrphanSecrets:
    """Prune discovers orphans in the runtime and reports no names back."""

    @pytest.mark.usefixtures("stub_engines")
    def test_secrets_for_users_off_the_roster_are_removed(self, runner, tmp_path, monkeypatch):
        root = _make_repo(tmp_path)
        monkeypatch.chdir(root)
        runner.invoke(users, ["seed"])
        alice_before = read_env(root)[ALICE_SECRET]
        # Bob leaves the roster the way prune's docstring describes: hand-edited
        # out of the rendered config without a decommission.
        (root / "build" / "config.yml").write_text(RENDERED_CONFIG_ALICE_ONLY, encoding="utf-8")

        result = runner.invoke(users, ["prune", "--yes"])

        assert result.exit_code == 0
        stored = read_env(root)
        assert BOB_SECRET not in stored
        assert stored[ALICE_SECRET] == alice_before

    @pytest.mark.usefixtures("stub_engines")
    def test_dry_run_removes_nothing(self, runner, tmp_path, monkeypatch):
        root = _make_repo(tmp_path)
        monkeypatch.chdir(root)
        runner.invoke(users, ["seed"])
        (root / "build" / "config.yml").write_text(RENDERED_CONFIG_ALICE_ONLY, encoding="utf-8")
        before = (root / ENV_LOCAL_FILENAME).read_text(encoding="utf-8")

        result = runner.invoke(users, ["prune", "--dry-run"])

        assert result.exit_code == 0
        assert (root / ENV_LOCAL_FILENAME).read_text(encoding="utf-8") == before

    @pytest.mark.usefixtures("stub_engines")
    def test_an_intact_roster_keeps_every_secret(self, runner, repo_root):
        runner.invoke(users, ["seed"])
        before = (repo_root / ENV_LOCAL_FILENAME).read_text(encoding="utf-8")

        result = runner.invoke(users, ["prune", "--yes"])

        assert result.exit_code == 0
        assert (repo_root / ENV_LOCAL_FILENAME).read_text(encoding="utf-8") == before

    @pytest.mark.usefixtures("repo_root", "stub_engines")
    def test_an_unwritable_env_warns_without_failing_the_prune(self, runner, monkeypatch):
        def _fail(*_args, **_kwargs):
            raise OSError("read-only file system")

        monkeypatch.setattr(auth_credentials, "purge_orphan_terminal_secrets", _fail)

        result = runner.invoke(users, ["prune", "--yes"])

        assert result.exit_code == 0, result.output
        assert "read-only file system" in result.output


class TestTheDeployEnvItself:
    """Where the secrets land, and what they must not disturb."""

    @pytest.mark.usefixtures("stub_engines")
    def test_the_deploy_env_is_created_0600(self, runner, repo_root):
        runner.invoke(users, ["seed"])

        assert (repo_root / ENV_LOCAL_FILENAME).stat().st_mode & 0o777 == 0o600

    @pytest.mark.usefixtures("stub_engines")
    def test_nothing_is_written_to_env_auth(self, runner, repo_root):
        runner.invoke(users, ["seed"])

        assert not (repo_root / ".env.auth").exists()

    @pytest.mark.usefixtures("stub_engines")
    def test_an_operators_other_variables_survive(self, runner, repo_root):
        (repo_root / ENV_LOCAL_FILENAME).write_text(
            "# my notes\nCBORG_API_KEY=llm-secret\n", encoding="utf-8"
        )

        runner.invoke(users, ["seed"])

        text = (repo_root / ENV_LOCAL_FILENAME).read_text(encoding="utf-8")
        assert "# my notes" in text
        assert "CBORG_API_KEY=llm-secret" in text

    @pytest.mark.usefixtures("stub_engines")
    def test_a_roster_that_cannot_be_keyed_refuses_rather_than_guessing(
        self, runner, tmp_path, monkeypatch
    ):
        """Two usernames on one env-var suffix would share a single secret — one
        user's key opening another's terminal."""
        colliding = yaml.safe_load(RENDERED_CONFIG)
        colliding["modules"]["web_terminals"]["users"] = [
            {"name": "alice-b", "index": 0},
            {"name": "alice_b", "index": 1},
        ]
        root = _make_repo(tmp_path, yaml.safe_dump(colliding))
        monkeypatch.chdir(root)

        result = runner.invoke(users, ["seed"])

        assert result.exit_code != 0
        assert not (root / ENV_LOCAL_FILENAME).exists()

    @pytest.mark.usefixtures("stub_engines")
    def test_a_repo_with_no_roster_writes_no_env_at_all(self, runner, tmp_path, monkeypatch):
        rosterless = yaml.safe_load(RENDERED_CONFIG)
        rosterless["modules"]["web_terminals"].pop("users")
        root = _make_repo(tmp_path, yaml.safe_dump(rosterless))
        monkeypatch.chdir(root)

        result = runner.invoke(users, ["seed"])

        assert result.exit_code == 0
        assert not (root / ENV_LOCAL_FILENAME).exists()

    @pytest.mark.usefixtures("stub_engines")
    def test_the_verb_writes_the_repo_root_env_not_one_under_build(
        self, runner, repo_root, monkeypatch
    ):
        """The repo root's .env is the file compose interpolates from; the verbs
        chdir there, so a bare relative path would be right by accident."""
        subdir = repo_root / "deep" / "nested"
        subdir.mkdir(parents=True)
        monkeypatch.chdir(subdir)

        result = runner.invoke(users, ["seed"])

        assert result.exit_code == 0
        assert ALICE_SECRET in read_env(repo_root)
        assert not (subdir / ENV_LOCAL_FILENAME).exists()
        assert not (repo_root / "build" / ENV_LOCAL_FILENAME).exists()

    @pytest.mark.usefixtures("stub_engines")
    def test_the_working_directory_is_restored_afterwards(
        self, runner, repo_root, monkeypatch, tmp_path
    ):
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)

        runner.invoke(users, ["seed", "--repo", str(repo_root)])

        assert Path(os.getcwd()).resolve() == elsewhere.resolve()


#: The same deployment with the one field an absolute URL needs. `deploy.fqdn`
#: is what the render builds every external link from — the landing URL, the
#: OIDC redirect_uri, and the per-user login URL — so a repo without it can name
#: no origin at all.
RENDERED_CONFIG_WITH_FQDN = RENDERED_CONFIG.replace(
    "llm:",
    "deploy:\n  host: dls-deploy\n  fqdn: dls-deploy.example.org\nllm:",
)


#: The same deployment behind a login wall, with one entry still carrying the
#: retired `login: false` — which no longer puts it outside the wall.
RENDERED_CONFIG_WALLED = RENDERED_CONFIG_WITH_FQDN.replace(
    "    users:\n",
    "    auth:\n      method: password\n      allow_insecure_http: true\n    users:\n",
).replace(
    "      - name: bob\n        index: 1\n",
    "      - name: bob\n        index: 1\n"
    "      - name: kiosk\n        index: 2\n        login: false\n",
)


#: The same deployment thrown OPEN: nginx vouches for every terminal itself,
#: so there is no login page and no `?token=` URL either.
RENDERED_CONFIG_OPEN = RENDERED_CONFIG_WITH_FQDN.replace(
    "    users:\n",
    "    auth:\n      method: none\n    users:\n",
)


@pytest.fixture
def repo_with_origin(tmp_path, monkeypatch):
    root = _make_repo(tmp_path, RENDERED_CONFIG_WITH_FQDN)
    monkeypatch.chdir(root)
    return root


@pytest.fixture
def open_repo(tmp_path, monkeypatch):
    """An `auth.method: none` deployment: open, navigation-only."""
    root = _make_repo(tmp_path, RENDERED_CONFIG_OPEN)
    monkeypatch.chdir(root)
    return root


@pytest.fixture
def walled_repo(tmp_path, monkeypatch):
    """A password-authenticated deployment whose `kiosk` entry carries the retired key."""
    root = _make_repo(tmp_path, RENDERED_CONFIG_WALLED)
    monkeypatch.chdir(root)
    return root


class TestLoginUrl:
    """``osprey users login-url`` — the only way into a token-gated terminal.

    With `auth.method: token` (the default) nginx injects no operator secret
    and runs no login flow, so the per-user app's own gate is the only one
    and a browser gets past it exactly once, by opening that user's `?token=`
    URL. Nothing else in the multi-user shape hands that URL out.
    """

    @pytest.mark.usefixtures("stub_engines")
    def test_prints_the_users_own_login_url(self, runner, repo_with_origin):
        runner.invoke(users, ["seed"])
        secret = read_env(repo_with_origin)[ALICE_SECRET]

        result = runner.invoke(users, ["login-url", "alice"])

        assert result.exit_code == 0
        assert (
            result.stdout.strip() == f"http://dls-deploy.example.org:8080/u/alice/?token={secret}"
        )

    @pytest.mark.usefixtures("repo_with_origin", "stub_engines")
    def test_stdout_carries_the_url_and_nothing_else(self, runner):
        """So `osprey users login-url alice | pbcopy` copies a working URL.

        The warning about what the URL contains is real and must be printed —
        just not onto the stream a pipe is reading.
        """
        runner.invoke(users, ["seed"])

        result = runner.invoke(users, ["login-url", "alice"])

        assert result.exit_code == 0
        assert len(result.stdout.strip().splitlines()) == 1
        assert result.stdout.startswith("http://")
        # The caution is not silently dropped; it goes to stderr.
        assert "secret" in result.stderr.lower()

    @pytest.mark.usefixtures("stub_engines")
    def test_a_long_url_is_printed_on_one_unwrapped_line(self, runner, tmp_path, monkeypatch):
        """The URL goes through the renderer, which wraps by default.

        A newline folded into the middle of a URL an operator is about to paste
        produces a link that silently 404s, and the fold moves with the
        terminal width — so it would not reproduce for whoever is asked about
        it. `output.report` prints with soft_wrap for exactly this reason;
        pinned here because it is a property of the renderer, not of this verb.
        """
        long_host = "a-really-quite-long-deployment-hostname.subdomain.example.org"
        root = _make_repo(
            tmp_path, RENDERED_CONFIG_WITH_FQDN.replace("dls-deploy.example.org", long_host)
        )
        monkeypatch.chdir(root)
        secret = "Zx9-thisIsAVeryLongOperatorSecretValue-abcdefghijklmnop_0123456789"
        (root / ENV_LOCAL_FILENAME).write_text(f"{ALICE_SECRET}={secret}\n", encoding="utf-8")

        result = runner.invoke(users, ["login-url", "alice"])

        assert result.exit_code == 0
        assert result.stdout == f"http://{long_host}:8080/u/alice/?token={secret}\n"

    @pytest.mark.usefixtures("stub_engines")
    def test_each_user_gets_their_own_secret(self, runner, repo_with_origin):
        """One secret per user is the isolation the carrier exists to establish;
        a URL that handed out a shared value would erase it."""
        runner.invoke(users, ["seed"])
        stored = read_env(repo_with_origin)

        alice = runner.invoke(users, ["login-url", "alice"]).stdout.strip()
        bob = runner.invoke(users, ["login-url", "bob"]).stdout.strip()

        assert stored[ALICE_SECRET] in alice
        assert stored[BOB_SECRET] in bob
        assert stored[BOB_SECRET] not in alice
        assert stored[ALICE_SECRET] not in bob

    @pytest.mark.usefixtures("stub_engines")
    def test_a_hand_pinned_secret_is_percent_encoded_into_the_query(self, runner, repo_with_origin):
        """A minted secret needs no escaping; one an operator pinned by hand may."""
        (repo_with_origin / ENV_LOCAL_FILENAME).write_text(
            f"{ALICE_SECRET}=a+b/c=d\n", encoding="utf-8"
        )

        result = runner.invoke(users, ["login-url", "alice"])

        assert result.exit_code == 0
        assert result.stdout.strip().endswith("?token=a%2Bb%2Fc%3Dd")

    @pytest.mark.usefixtures("repo_with_origin", "stub_engines")
    def test_a_user_off_the_roster_is_refused_by_name(self, runner):
        """Named before the secret is looked up: a user who is not on the roster
        has no variable to be missing, and reporting the absent variable would
        send an operator to edit .env over what is really a roster edit."""
        runner.invoke(users, ["seed"])

        result = runner.invoke(users, ["login-url", "eve"])

        assert result.exit_code != 0
        combined = result.stdout + result.stderr
        assert "eve" in combined
        assert "alice" in combined and "bob" in combined
        assert "http://" not in result.stdout

    @pytest.mark.usefixtures("repo_with_origin", "stub_engines")
    def test_an_unminted_secret_is_refused_with_the_verb_that_mints_it(self, runner):
        """No `.env` at all: the deployment has never been started. The remedy is
        the mint, which runs in every auth method, not a value to invent."""
        result = runner.invoke(users, ["login-url", "alice"])

        assert result.exit_code != 0
        combined = result.stdout + result.stderr
        assert ALICE_SECRET in combined
        assert "osprey up" in combined
        assert "http://" not in result.stdout

    @pytest.mark.usefixtures("stub_engines")
    def test_a_blank_secret_is_refused_rather_than_handed_out(self, runner, repo_with_origin):
        """A present-but-empty variable builds a URL with an empty token, which
        the app refuses — an operator would read that as their own mistake."""
        (repo_with_origin / ENV_LOCAL_FILENAME).write_text(f"{ALICE_SECRET}=\n", encoding="utf-8")

        result = runner.invoke(users, ["login-url", "alice"])

        assert result.exit_code != 0
        assert "token=" not in result.stdout

    @pytest.mark.usefixtures("stub_engines")
    def test_a_user_behind_the_login_wall_is_refused_and_told_where_they_sign_in(
        self, runner, walled_repo
    ):
        """The URL is inert for a walled user, so printing it leaks a live
        credential for nothing.

        nginx's `auth_request` denies the request before the app ever sees the
        `?token=`, and even after a successful sidecar login the gated location
        forwards `Cookie ""` — so the token->cookie exchange the URL exists to
        trigger can never apply. The refusal names the page they DO sign in on.
        """
        runner.invoke(users, ["seed"])

        result = runner.invoke(users, ["login-url", "alice"])

        assert result.exit_code != 0
        combined = result.stdout + result.stderr
        assert "http://dls-deploy.example.org:8080/auth/login" in combined
        # No URL and no secret anywhere: refusing is the whole point. (The
        # explanation names the `?token=` mechanism, so the URL is matched on
        # its path rather than on the query it would have carried.)
        assert "/u/alice/" not in combined
        assert read_env(walled_repo)[ALICE_SECRET] not in combined

    @pytest.mark.usefixtures("stub_engines")
    def test_a_user_on_an_open_deployment_is_refused_and_told_the_plain_address(
        self, runner, open_repo
    ):
        """`auth.method: none` vouches for every non-exempt terminal itself, so
        there is neither a login page nor a `?token=` exchange to trade — the
        refusal must name the terminal's own address, not the login page a
        walled deployment would.
        """
        runner.invoke(users, ["seed"])

        result = runner.invoke(users, ["login-url", "alice"])

        assert result.exit_code != 0
        combined = result.stdout + result.stderr
        assert "http://dls-deploy.example.org:8080/u/alice/" in combined
        assert "/auth/login" not in combined
        # No live secret anywhere: refusing is the whole point. (The
        # explanation names the `?token=` mechanism, so the URL is matched on
        # its path rather than on the query it would have carried.)
        assert read_env(open_repo)[ALICE_SECRET] not in combined

    @pytest.mark.usefixtures("stub_engines")
    def test_the_retired_login_key_does_not_exempt_an_entry_from_the_refusal(
        self, runner, walled_repo
    ):
        """`login: false` used to put one entry outside the wall and make this
        verb answer for it. The key is retired: an entry still carrying it
        signs in through the login page like its neighbours, so the verb
        refuses and names that page instead of printing a live secret."""
        runner.invoke(users, ["seed"])
        secret = read_env(walled_repo)["OSPREY_TERMINAL_SECRET_KIOSK"]

        result = runner.invoke(users, ["login-url", "kiosk"])

        assert result.exit_code != 0
        combined = result.stdout + result.stderr
        assert "/auth/login" in combined
        assert secret not in combined

    @pytest.mark.usefixtures("repo_root", "stub_engines")
    def test_a_deployment_with_no_fqdn_says_which_key_is_missing(self, runner):
        """`deploy.fqdn` is the only host this deployment records; without it
        there is no origin to put in front of the path, and a URL built from
        `localhost` would be one the containers' own Origin check refuses."""
        runner.invoke(users, ["seed"])

        result = runner.invoke(users, ["login-url", "alice"])

        assert result.exit_code != 0
        assert "fqdn" in (result.stdout + result.stderr)


# ---------------------------------------------------------------------------
# Person files: ``users/<name>.yml`` beside ``profile.yml``
# ---------------------------------------------------------------------------

#: The rendered catalog entry the last build made for alice's person file.
_ALICE_PERSON_RENDER = (
    "    renders:\n"
    "      alice:\n"
    "        kind: person\n"
    "        project: demo-project-alice\n"
    "        project_path: build/demo-project-alice\n"
    "        tier: readonly\n"
)


def _with_alice_person_render(rendered: str) -> str:
    assert "\n    users:\n" in rendered
    return rendered.replace("\n    users:\n", "\n" + _ALICE_PERSON_RENDER + "    users:\n", 1)


def _write_person_file(root: Path, name: str) -> Path:
    path = root / "users" / f"{name}.yml"
    path.parent.mkdir(exist_ok=True)
    path.write_text("config:\n  web.theme: dark\n", encoding="utf-8")
    return path


def _list_json(runner) -> dict:
    import json

    result = runner.invoke(users, ["list", "--json"])
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


class TestListMarksPersonFiles:
    """`osprey users list` marks exactly the people who have a person file."""

    def test_only_people_with_a_file_are_marked(self, runner, tmp_path, monkeypatch):
        root = _make_repo(tmp_path, _with_alice_person_render(RENDERED_CONFIG))
        monkeypatch.chdir(root)
        _write_person_file(root, "alice")

        document = _list_json(runner)

        cards = {card["name"]: card for card in document["cards"]}
        assert cards["alice"]["own_file"] == "users/alice.yml"
        assert cards["bob"]["own_file"] is None
        assert document["own_files_not_built"] == []

        result = runner.invoke(users, ["list"])
        assert result.exit_code == 0, result.output
        rows = {line.split()[0]: line for line in result.output.splitlines() if line.strip()}
        assert "users/alice.yml" in rows["alice"]
        assert "users/" not in rows["bob"]
        assert "not built yet" not in result.output

    @pytest.mark.usefixtures("repo_root")
    def test_a_repo_without_person_files_marks_nobody(self, runner):
        document = _list_json(runner)

        assert all(card["own_file"] is None for card in document["cards"])
        assert document["own_files_not_built"] == []

    def test_a_file_the_last_build_did_not_render_is_not_built_yet(self, runner, repo_root):
        _write_person_file(repo_root, "bob")

        document = _list_json(runner)
        cards = {card["name"]: card for card in document["cards"]}
        assert cards["bob"]["own_file"] == "users/bob.yml"
        assert document["own_files_not_built"] == ["bob"]

        result = runner.invoke(users, ["list"])
        bob_row = next(
            line for line in result.output.splitlines() if line.strip().startswith("bob")
        )
        assert "users/bob.yml (not built yet)" in bob_row
        assert "osprey build" in result.output

    def test_a_built_file_that_is_gone_is_not_built_yet(self, runner, tmp_path, monkeypatch):
        """The catalog still renders alice's file, but the file was deleted."""
        root = _make_repo(tmp_path, _with_alice_person_render(RENDERED_CONFIG))
        monkeypatch.chdir(root)

        document = _list_json(runner)
        cards = {card["name"]: card for card in document["cards"]}
        assert cards["alice"]["own_file"] is None
        assert document["own_files_not_built"] == ["alice"]

        result = runner.invoke(users, ["list"])
        footer = [line for line in result.output.splitlines() if "not built yet" in line]
        assert footer and "alice" in footer[0]
        assert "users/" not in next(
            line for line in result.output.splitlines() if line.strip().startswith("alice")
        )


class TestRemoveDeletesThePersonFile:
    """`osprey users remove` takes the person file with the roster entry."""

    def test_removal_deletes_the_file(self, runner, repo_root, stub_engines):
        path = _write_person_file(repo_root, "alice")
        bob = _write_person_file(repo_root, "bob")

        result = runner.invoke(users, ["remove", "alice", "--yes"])

        assert result.exit_code == 0, result.output
        assert not path.exists()
        assert bob.is_file()
        assert "users/alice.yml" in result.output
        assert len(stub_engines["decommission_user"]) == 1

    def test_resuming_a_half_done_removal_deletes_the_file(self, runner, tmp_path, monkeypatch):
        root = _make_repo(tmp_path, RENDERED_CONFIG_ALICE_ONLY)
        monkeypatch.chdir(root)
        path = _write_person_file(root, "bob")

        result = runner.invoke(users, ["remove", "bob", "--yes"])

        assert result.exit_code == 0, result.output
        assert not path.exists()

    def test_a_dangling_file_is_deleted_without_the_engine(self, runner, repo_root, stub_engines):
        """carol is on neither roster: only her file is left, and it alone goes."""
        path = _write_person_file(repo_root, "carol")
        profile_before = (repo_root / "profile.yml").read_text(encoding="utf-8")

        result = runner.invoke(users, ["remove", "carol"])

        assert result.exit_code == 0, result.output
        assert not path.exists()
        assert "users/carol.yml" in result.output
        assert stub_engines["decommission_user"] == []
        assert (repo_root / "profile.yml").read_text(encoding="utf-8") == profile_before

    @pytest.mark.usefixtures("repo_root")
    def test_no_file_and_no_roster_entry_still_reaches_the_engine(self, runner, stub_engines):
        runner.invoke(users, ["remove", "carol", "--yes"])

        assert len(stub_engines["decommission_user"]) == 1

    @pytest.mark.usefixtures("stub_engines")
    def test_a_re_added_user_does_not_inherit_the_old_file(self, runner, repo_root):
        _write_person_file(repo_root, "alice")
        runner.invoke(users, ["remove", "alice", "--yes"])

        (repo_root / "profile.yml").write_text(PROFILE_WITH_ROSTER, encoding="utf-8")

        assert not (repo_root / "users" / "alice.yml").exists()
        document = _list_json(runner)
        cards = {card["name"]: card for card in document["cards"]}
        assert cards["alice"]["own_file"] is None

    @pytest.mark.usefixtures("stub_engines")
    def test_a_failed_profile_write_keeps_the_file(self, runner, repo_root, monkeypatch):
        from osprey.cli import users_cmd

        path = _write_person_file(repo_root, "alice")

        def _fail(*_args, **_kwargs):
            raise OSError("read-only file system")

        monkeypatch.setattr(users_cmd, "_drop_user_from_profile_roster", _fail)

        result = runner.invoke(users, ["remove", "alice", "--yes"])

        assert result.exit_code != 0
        assert path.is_file()

    @pytest.mark.usefixtures("stub_engines")
    def test_a_declined_engine_keeps_the_file(self, runner, repo_root, monkeypatch):
        path = _write_person_file(repo_root, "alice")

        def _refuse(*_args, **_kwargs):
            raise RuntimeError("declined")

        monkeypatch.setattr(lifecycle, "decommission_user", _refuse)

        result = runner.invoke(users, ["remove", "alice"])

        assert result.exit_code != 0
        assert path.is_file()

    @pytest.mark.usefixtures("stub_engines")
    def test_a_name_that_is_not_a_plain_file_name_touches_nothing(self, runner, repo_root):
        """`../profile` must never resolve to `profile.yml`."""
        (repo_root / "users").mkdir()

        runner.invoke(users, ["remove", "../profile", "--yes"])

        assert (repo_root / "profile.yml").is_file()
