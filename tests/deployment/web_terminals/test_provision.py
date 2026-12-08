"""Unit tests for the web-terminal deploy orchestration entrypoints.

Covers ``osprey.deployment.web_terminals.provision`` in isolation: the web
stack's own ``compose down``, the single post-``up`` force-recreate (podman
image drift), the ``preflight_web_terminals`` auth-credential provisioning
(mint order and the fail-closed gate), and the auth sidecar's image
production (registry-mode sidecar image name, local-mode build, pull
scoping) plus the shared force-recreate primitive. The
``_start_stack`` orchestration that wires the provisioning modules together
lives in ``tests/deployment/test_container_lifecycle.py``; the split-out
provisioning steps have their own modules and test files
(``test_render_images.py``, ``test_env_production.py``,
``test_auth_credentials.py``, ``test_postup_hooks.py``).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from osprey.agent_runner.tool_names import DENY_DEFAULTS
from osprey.deployment.web_terminals import provision
from osprey.deployment.web_terminals.artifacts import (
    BashLaunchTokenConflictError,
    OpenModeEgressError,
)
from osprey.deployment.web_terminals.auth_credentials import (
    AUTH_ENV_FILENAME,
    SESSION_SECRET_VARS,
    TERMINAL_SECRET_VAR_PREFIX,
    AuthCredentialsResult,
    AuthSecretsResult,
    TerminalSecretsResult,
)
from osprey.deployment.web_terminals.roster import RENDER_CATALOG_REQUIRED
from osprey.services.auth_sidecar.roster_env import PW_HASH_VAR_PREFIX
from osprey_connectors.dotenv import ENV_LOCAL_FILENAME, parse_dotenv_file
from tests._scoped_stdlib import scoped
from tests.deployment._fake_run import completed

# The unwritable-path cases below rely on the OS honoring a read-only mode.
# root ignores it, so those assertions would be vacuous there.
running_as_root = hasattr(os, "geteuid") and os.geteuid() == 0


# ---------------------------------------------------------------------------
# deploy_down_web_terminals -- the web stack's own `compose down`
# ---------------------------------------------------------------------------


def test_deploy_down_web_terminals_runs_compose_down_on_web_file(monkeypatch, tmp_path):
    """With a rendered build/docker-compose.web.yml, the web stack gets its own
    `compose ... down` under the pinned compose project — the mirror of
    deploy_up_web_terminals' second invocation. Without it the fixed-name
    `<project>-web-<user>`/`<project>-nginx` containers outlive every
    `osprey down` and the next web-terminals deploy on the host dies at `up`
    with a container-name Conflict."""
    monkeypatch.chdir(tmp_path)
    _write_web_compose(tmp_path, "services: {}\n")

    recorded: dict = {}

    def _fake_run(cmd, **kwargs):
        recorded["cmd"] = cmd
        recorded["env"] = kwargs.get("env")
        return completed()

    scoped(monkeypatch, provision, "subprocess", run=_fake_run)
    monkeypatch.setattr(provision, "get_runtime_command", lambda config=None: ["docker", "compose"])

    provision.deploy_down_web_terminals(
        {"project_name": "myproj"}, dict(os.environ), ["--env-file", ".env"]
    )

    assert recorded["cmd"] == [
        "docker",
        "compose",
        # Global flags precede the -f list; docker only (see
        # runtime_helper.with_plain_progress).
        "--progress",
        "plain",
        # The pinned base — repo root as project directory, the rendered file
        # addressed under build/ (compose_generator.compose_base_cmd).
        "--project-directory",
        str(tmp_path),
        "-f",
        str(tmp_path / "build" / "docker-compose.web.yml"),
        "--env-file",
        ".env",
        "down",
    ]
    assert recorded["env"]["COMPOSE_PROJECT_NAME"] == "myproj"


def test_deploy_down_web_terminals_noop_without_web_file(monkeypatch, tmp_path):
    """No rendered web compose file (nothing was ever deployed from this root,
    or the render predates web terminals) → no compose invocation at all."""
    monkeypatch.chdir(tmp_path)

    def _unexpected_run(cmd, **kwargs):
        raise AssertionError(f"unexpected subprocess.run: {cmd}")

    scoped(monkeypatch, provision, "subprocess", run=_unexpected_run)

    provision.deploy_down_web_terminals({"project_name": "myproj"}, dict(os.environ), [])


# ---------------------------------------------------------------------------
# _reconcile_web_stack_recreates -- the single post-`up` force-recreate
# ---------------------------------------------------------------------------

_WEB_COMPOSE = (
    "services:\n"
    "  nginx:\n"
    "    image: nginx:1.31.10-alpine\n"
    "    container_name: als-nginx\n"
    "  web-alice:\n"
    "    image: reg/web-terminal:latest\n"
    "    container_name: als-web-alice\n"
    "  web-bob:\n"
    "    image: reg/web-terminal-analysis:latest\n"
    "    container_name: als-web-bob\n"
)

_WEB_CMD = ["podman", "compose", "-f", "docker-compose.web.yml"]
_RUN_ENV = {"COMPOSE_PROJECT_NAME": "als"}


def _write_web_compose(tmp_path, body: str = _WEB_COMPOSE):
    """Render a web compose file where every invocation addresses it: build/."""
    build = tmp_path / "build"
    build.mkdir(parents=True, exist_ok=True)
    (build / "docker-compose.web.yml").write_text(body, encoding="utf-8")


def _patch_ids(monkeypatch, image_ids, container_ids):
    monkeypatch.setattr(
        provision, "get_image_id", lambda runtime, image, env=None: image_ids[image]
    )
    monkeypatch.setattr(
        provision,
        "get_container_image_id",
        lambda runtime, container, env=None: container_ids[container],
    )


def test_reconcile_force_recreates_only_drifted_services(monkeypatch, tmp_path):
    """podman + a single service whose running image ID drifted from its tag →
    exactly one `up -d --force-recreate <that service>`, delta-scoped, under the
    same web_cmd/env as the preceding `up`."""
    monkeypatch.chdir(tmp_path)
    _write_web_compose(tmp_path)
    monkeypatch.setattr(provision, "get_runtime_command", lambda config=None: ["podman", "compose"])
    _patch_ids(
        monkeypatch,
        image_ids={
            "nginx:1.31.10-alpine": "idnginx",
            "reg/web-terminal:latest": "idNEW",
            "reg/web-terminal-analysis:latest": "idbob",
        },
        container_ids={
            "als-nginx": "idnginx",
            "als-web-alice": "idOLD",  # stale: still on the pre-pull image
            "als-web-bob": "idbob",
        },
    )
    recorded = []

    def _fake_run(cmd, **kwargs):
        recorded.append((cmd, kwargs.get("env")))
        return completed()

    scoped(monkeypatch, provision, "subprocess", run=_fake_run)
    scoped(monkeypatch, "osprey.deployment.subprocess_capture", "subprocess", run=_fake_run)

    provision._reconcile_web_stack_recreates({}, _WEB_CMD, _RUN_ENV)

    assert len(recorded) == 1
    cmd, env = recorded[0]
    assert cmd == [
        "podman",
        "compose",
        "-f",
        "docker-compose.web.yml",
        "up",
        "-d",
        "--force-recreate",
        "web-alice",
    ]
    assert env == _RUN_ENV


def test_reconcile_noop_when_all_images_match(monkeypatch, tmp_path):
    """podman + every running image ID matches its tag → no compose command."""
    monkeypatch.chdir(tmp_path)
    _write_web_compose(tmp_path)
    monkeypatch.setattr(provision, "get_runtime_command", lambda config=None: ["podman", "compose"])
    ids = {
        "nginx:1.31.10-alpine": "idnginx",
        "reg/web-terminal:latest": "idalice",
        "reg/web-terminal-analysis:latest": "idbob",
    }
    _patch_ids(
        monkeypatch,
        image_ids=ids,
        container_ids={"als-nginx": "idnginx", "als-web-alice": "idalice", "als-web-bob": "idbob"},
    )

    def _unexpected_run(cmd, **kwargs):
        raise AssertionError(f"unexpected subprocess.run: {cmd}")

    scoped(monkeypatch, provision, "subprocess", run=_unexpected_run)

    provision._reconcile_web_stack_recreates({}, _WEB_CMD, _RUN_ENV)


def test_reconcile_skipped_entirely_on_docker(monkeypatch, tmp_path):
    """docker runtime → the reconcile is skipped before any inspect or compose
    call (docker compose already recreates after a re-pull)."""
    monkeypatch.chdir(tmp_path)
    _write_web_compose(tmp_path)
    monkeypatch.setattr(provision, "get_runtime_command", lambda config=None: ["docker", "compose"])

    def _boom(*args, **kwargs):
        raise AssertionError("must not inspect or run compose on docker")

    monkeypatch.setattr(provision, "get_image_id", _boom)
    monkeypatch.setattr(provision, "get_container_image_id", _boom)
    scoped(monkeypatch, provision, "subprocess", run=_boom)

    provision._reconcile_web_stack_recreates({}, _WEB_CMD, _RUN_ENV)


def test_reconcile_skips_service_on_inspect_error_without_raising(monkeypatch, tmp_path):
    """A service whose image or container can't be inspected (None) is skipped,
    never aborting the deploy; with the rest matching, no recreate runs."""
    monkeypatch.chdir(tmp_path)
    _write_web_compose(tmp_path)
    monkeypatch.setattr(provision, "get_runtime_command", lambda config=None: ["podman", "compose"])
    _patch_ids(
        monkeypatch,
        image_ids={
            "nginx:1.31.10-alpine": "idnginx",
            "reg/web-terminal:latest": None,  # image inspect failed / never pulled
            "reg/web-terminal-analysis:latest": "idbob",
        },
        container_ids={
            "als-nginx": "idnginx",
            "als-web-alice": "idOLD",  # would differ, but image side is None → skipped
            "als-web-bob": None,  # container not created yet → skipped
        },
    )

    def _unexpected_run(cmd, **kwargs):
        raise AssertionError(f"unexpected subprocess.run: {cmd}")

    scoped(monkeypatch, provision, "subprocess", run=_unexpected_run)

    # No raise, no compose invocation.
    provision._reconcile_web_stack_recreates({}, _WEB_CMD, _RUN_ENV)


def test_reconcile_skipped_when_compose_file_unreadable(monkeypatch, tmp_path):
    """podman but no rendered docker-compose.web.yml at the root → advisory skip,
    no inspect, no compose command, no raise."""
    monkeypatch.chdir(tmp_path)  # no compose file written
    monkeypatch.setattr(provision, "get_runtime_command", lambda config=None: ["podman", "compose"])

    def _boom(*args, **kwargs):
        raise AssertionError("must not inspect or run compose when the file is unreadable")

    monkeypatch.setattr(provision, "get_image_id", _boom)
    scoped(monkeypatch, provision, "subprocess", run=_boom)

    provision._reconcile_web_stack_recreates({}, _WEB_CMD, _RUN_ENV)


# ---------------------------------------------------------------------------
# preflight_web_terminals -- auth credential provisioning and the gate
# ---------------------------------------------------------------------------


def _auth_config(method: str, users=("alice", "bob"), auth_image="reg/osprey-auth:1") -> dict:
    """A registry-mode web-terminals config with `method` authentication.

    Carries an `auth.image` by default because the config has no `registry.url`
    to name the sidecar under (see the sidecar-image section below); pass None
    to exercise that requirement.
    """
    auth: dict = {"method": method}
    if auth_image is not None:
        auth["image"] = auth_image
    return {
        "project_name": "als_controls",
        "facility": {"prefix": "als"},
        "modules": {
            "web_terminals": {
                "users": list(users),
                "default_tier": "assistant",
                "renders": {
                    "assistant": {
                        "kind": "tier",
                        "project": "als_controls-assistant",
                        "project_path": _DEFAULT_TIER_PATH,
                    }
                },
                "auth": auth,
            }
        },
    }


#: Where the default tier of :func:`_auth_config` is rendered.
_DEFAULT_TIER_PATH = "build/als_controls-assistant"


def _write_default_tier_settings(project_root: Path) -> None:
    """Ship the default tier's rendered `.claude/settings.json`, as a build does.

    The open-mode gate reads it and fails closed on its absence. Every real
    build renders one; a fixture root without one models a deployment that
    cannot exist, and would make `auth.method: none` unreachable in tests that
    are not about the gate at all.

    A root this cannot be written to is left alone rather than failed on: the
    unwritable-root cases below are about a different refusal entirely, and none of
    them runs an open deployment.
    """
    import contextlib
    import json

    settings = project_root / _DEFAULT_TIER_PATH / ".claude" / "settings.json"
    with contextlib.suppress(OSError):
        settings.parent.mkdir(parents=True, exist_ok=True)
        settings.write_text(
            json.dumps({"permissions": {"deny": list(DENY_DEFAULTS)}}), encoding="utf-8"
        )


def _run_preflight(monkeypatch, project_root: Path, config: dict):
    """Run the preflight from `project_root` with the non-auth steps neutered.

    ``ensure_env_production`` has its own fail-closed gate (and would raise on
    a registry-mode root with no .env.production); it is covered by
    test_env_production.py, so stub it out to keep these assertions about auth.
    """
    _write_default_tier_settings(project_root)
    monkeypatch.chdir(project_root)
    monkeypatch.setattr(provision, "ensure_env_production", lambda config, root: None)
    return provision.preflight_web_terminals(config)


def _credentials_result(
    path: Path, *, changed=False, missing=(), users=()
) -> AuthCredentialsResult:
    return AuthCredentialsResult(
        env_auth_path=path,
        changed=changed,
        minted=(),
        hashed_from_plaintext=(),
        preexisting=tuple(users),
        missing=tuple(missing),
    )


def _secrets_result(path: Path, *, changed=False, missing=()) -> AuthSecretsResult:
    return AuthSecretsResult(
        env_auth_path=path,
        changed=changed,
        minted=(),
        preexisting=SESSION_SECRET_VARS,
        missing=tuple(missing),
    )


def _stub_clean_provisioning(monkeypatch, tmp_path):
    """Both provisioning calls succeed, change nothing, and leave nothing missing."""
    env_auth = tmp_path / AUTH_ENV_FILENAME
    monkeypatch.setattr(
        provision,
        "ensure_auth_credentials",
        lambda usernames, root, **kwargs: _credentials_result(env_auth),
    )
    monkeypatch.setattr(
        provision, "ensure_auth_session_secrets", lambda root: _secrets_result(env_auth)
    )


@pytest.mark.parametrize("image_source", ["local", "registry"])
def test_preflight_mints_credentials_then_secrets_for_the_roster(
    monkeypatch, tmp_path, image_source
):
    """Order is load-bearing and explicit: the roster's password hashes first,
    then the signing secrets, both keyed off the project root and both handed
    the plain roster names (never the normalized env-var suffixes).

    Run in BOTH image-source modes: the sidecar needs its credentials whatever
    the images come from, and only registry mode was exercised until the
    parametrize was added."""
    calls: list[tuple] = []
    env_auth = tmp_path / AUTH_ENV_FILENAME

    def _fake_credentials(usernames, project_root, **kwargs):
        calls.append(("credentials", list(usernames), str(project_root)))
        return _credentials_result(env_auth, users=usernames)

    def _fake_secrets(project_root):
        calls.append(("secrets", str(project_root)))
        return _secrets_result(env_auth)

    monkeypatch.setattr(provision, "ensure_auth_credentials", _fake_credentials)
    monkeypatch.setattr(provision, "ensure_auth_session_secrets", _fake_secrets)
    # Local mode resolves renders and verifies their renders; neither is this
    # test's subject, and local mode needs no auth.image.
    monkeypatch.setattr(provision, "resolve_cards", lambda *a, **kw: [])
    monkeypatch.setattr(provision, "verify_renders", lambda *a, **kw: None)

    config = _auth_config("password", users=["alice", {"name": "bob-2", "index": 4}])
    config["modules"]["web_terminals"]["image_source"] = image_source
    _run_preflight(monkeypatch, tmp_path, config)

    assert [call[0] for call in calls] == ["credentials", "secrets"]
    assert calls[0][1] == ["alice", "bob-2"]
    assert calls[0][2] == str(tmp_path)
    assert calls[1][1] == str(tmp_path)


def test_preflight_mints_a_credential_for_an_entry_carrying_the_retired_login_key(
    monkeypatch, tmp_path
):
    """`login: false` used to leave an entry out of the password mint. The key
    is retired, so an entry still carrying it is behind the wall like its
    neighbours and gets its password minted with them."""
    calls: list[list[str]] = []
    env_auth = tmp_path / AUTH_ENV_FILENAME

    def _fake_credentials(
        usernames,
        project_root,  # noqa: ARG001 - ensure_auth_credentials's signature, the rest in **kwargs
        **kwargs,
    ):
        calls.append(list(usernames))
        return _credentials_result(env_auth, users=usernames)

    monkeypatch.setattr(provision, "ensure_auth_credentials", _fake_credentials)
    monkeypatch.setattr(
        provision, "ensure_auth_session_secrets", lambda root: _secrets_result(env_auth)
    )

    config = _auth_config(
        "password",
        users=[
            "alice",
            {"name": "ariel", "index": 1, "login": False},
            {"name": "bob", "index": 2, "login": True},
        ],
    )
    _run_preflight(monkeypatch, tmp_path, config)

    assert calls == [["alice", "ariel", "bob"]]


def test_preflight_mints_no_credential_for_a_shared_entry(monkeypatch, tmp_path):
    """A roster entry with `access: any` is left out of the password mint: a
    shared card holds no password of its own — verify checks the OPENER's
    credential — so a hash under its name would be a credential nothing ever
    checks, and a minted password printed for it would misdescribe how the
    card is opened."""
    calls: list[list[str]] = []
    env_auth = tmp_path / AUTH_ENV_FILENAME

    def _fake_credentials(
        usernames,
        project_root,  # noqa: ARG001 - ensure_auth_credentials's signature, the rest in **kwargs
        **kwargs,
    ):
        calls.append(list(usernames))
        return _credentials_result(env_auth, users=usernames)

    monkeypatch.setattr(provision, "ensure_auth_credentials", _fake_credentials)
    monkeypatch.setattr(
        provision, "ensure_auth_session_secrets", lambda root: _secrets_result(env_auth)
    )

    config = _auth_config(
        "password",
        users=[
            "alice",
            {"name": "ops", "index": 1, "access": "any"},
            {"name": "bob", "index": 2},
        ],
    )
    _run_preflight(monkeypatch, tmp_path, config)

    assert calls == [["alice", "bob"]]


# ---------------------------------------------------------------------------
# preflight_web_terminals -- per-user terminal secrets. Provisioned for EVERY
# deployment, outside the `auth.method: none` early return that governs the
# login credentials: a terminal secret is not a login, it is what lets a
# terminal refuse everything that did not arrive through nginx.
# ---------------------------------------------------------------------------


def _terminal_result(path: Path, *, missing=(), minted=()) -> TerminalSecretsResult:
    return TerminalSecretsResult(
        env_path=path,
        changed=bool(minted),
        minted=tuple(minted),
        preexisting=(),
        missing=tuple(missing),
    )


def test_preflight_mints_terminal_secrets_when_auth_is_off(monkeypatch, tmp_path):
    """The CF-4 invariant, at the seam: the mint sits OUTSIDE
    `_provision_auth_secrets`, so `auth.method: none` — the default, and the
    shape with nothing else between one user's browser and another user's
    terminal — still gets a per-user secret."""
    _run_preflight(monkeypatch, tmp_path, _auth_config("none"))

    stored = parse_dotenv_file(tmp_path / ENV_LOCAL_FILENAME)
    assert stored[f"{TERMINAL_SECRET_VAR_PREFIX}ALICE"]
    assert stored[f"{TERMINAL_SECRET_VAR_PREFIX}BOB"]
    assert (
        stored[f"{TERMINAL_SECRET_VAR_PREFIX}ALICE"] != stored[f"{TERMINAL_SECRET_VAR_PREFIX}BOB"]
    )


def test_an_auth_off_deploy_refuses_a_bad_roster_name_without_naming_auth(monkeypatch, tmp_path):
    """The mint's charset gate now reaches every deployment, so its refusal has
    to make sense to an operator who configured no authentication.

    Running the mint outside the `auth.method: none` early return means
    `USERNAME_CHARSET_RE` is enforced on rosters that were previously only
    linted — a real tightening, and one whose message used to send an auth-off
    operator looking for auth credentials they never configured.
    """
    with pytest.raises(RuntimeError) as excinfo:
        _run_preflight(monkeypatch, tmp_path, _auth_config("none", users=("Alice",)))

    message = str(excinfo.value)
    assert "web-terminal secrets" in message
    assert "auth credentials" not in message
    assert "'Alice'" in message
    # Nothing was written for a deploy that is being refused.
    assert not (tmp_path / ENV_LOCAL_FILENAME).exists()


def test_preflight_provisions_a_terminal_secret_for_a_shared_entry(monkeypatch, tmp_path):
    """The opposite of the password mint's rule, and deliberately so: a card
    opened with somebody else's credential is still a terminal needing a front
    door, so every roster entry is passed to the terminal mint."""
    calls: list[list[str]] = []

    def _fake_terminal(project_root, usernames):
        calls.append(list(usernames))
        return _terminal_result(Path(project_root) / ENV_LOCAL_FILENAME)

    monkeypatch.setattr(provision, "ensure_terminal_secrets", _fake_terminal)
    monkeypatch.setattr(
        provision, "ensure_auth_credentials", lambda users, root, **kw: _credentials_result(root)
    )
    monkeypatch.setattr(
        provision,
        "ensure_auth_session_secrets",
        lambda root: _secrets_result(Path(root) / AUTH_ENV_FILENAME),
    )

    config = _auth_config(
        "password",
        users=[
            "alice",
            {"name": "ariel", "index": 1, "access": "any"},
            {"name": "bob", "index": 2},
        ],
    )
    _run_preflight(monkeypatch, tmp_path, config)

    assert calls == [["alice", "ariel", "bob"]]


def test_preflight_aborts_naming_the_variable_when_a_secret_cannot_be_established(
    monkeypatch, tmp_path
):
    """The fail-closed gate. A roster user with no usable secret would get a
    terminal that refuses every request — including nginx's — so the deploy must
    stop here, and must name the variable an operator can set by hand."""
    var = f"{TERMINAL_SECRET_VAR_PREFIX}ALICE"
    monkeypatch.setattr(
        provision,
        "ensure_terminal_secrets",
        lambda root, users: _terminal_result(Path(root) / ENV_LOCAL_FILENAME, missing=(var,)),
    )

    with pytest.raises(RuntimeError) as excinfo:
        _run_preflight(monkeypatch, tmp_path, _auth_config("none"))

    message = str(excinfo.value)
    assert var in message
    assert str(tmp_path / ENV_LOCAL_FILENAME) in message


def test_the_terminal_mint_runs_after_the_auth_credential_mint(monkeypatch, tmp_path):
    """Ordering, pinned: the credential mint PRINTS a password once, and a
    refusal from the terminal gate arriving first would abort a deploy whose
    password the operator was never shown."""
    order: list[str] = []
    env_auth = tmp_path / AUTH_ENV_FILENAME

    def _fake_credentials(
        usernames,
        project_root,  # noqa: ARG001 - ensure_auth_credentials's signature, the rest in **kwargs
        **kwargs,
    ):
        order.append("credentials")
        return _credentials_result(env_auth, users=usernames)

    def _fake_secrets(_project_root):
        order.append("secrets")
        return _secrets_result(env_auth)

    def _fake_terminal(project_root, _usernames):
        order.append("terminal")
        return _terminal_result(Path(project_root) / ENV_LOCAL_FILENAME)

    monkeypatch.setattr(provision, "ensure_auth_credentials", _fake_credentials)
    monkeypatch.setattr(provision, "ensure_auth_session_secrets", _fake_secrets)
    monkeypatch.setattr(provision, "ensure_terminal_secrets", _fake_terminal)

    _run_preflight(monkeypatch, tmp_path, _auth_config("password"))

    assert order == ["credentials", "secrets", "terminal"]


def test_the_terminal_mint_is_idempotent_across_deploys(monkeypatch, tmp_path):
    """A redeploy must not rotate a secret: nginx and the running terminal were
    both created holding the current value, so a fresh one locks every user out
    until the whole web stack is recreated."""
    _run_preflight(monkeypatch, tmp_path, _auth_config("none"))
    before = (tmp_path / ENV_LOCAL_FILENAME).read_text(encoding="utf-8")

    _run_preflight(monkeypatch, tmp_path, _auth_config("none"))

    assert (tmp_path / ENV_LOCAL_FILENAME).read_text(encoding="utf-8") == before


def test_preflight_with_auth_none_touches_no_AUTH_credential_state(monkeypatch, tmp_path, caplog):
    """`auth.method: none` (the default) mints no LOGIN credential: no hash, no
    signing secret, no .env.auth, and no gitignore warning about it — even from
    a project root whose .gitignore does not cover the file.

    Terminal secrets are the deliberate exception and are asserted here rather
    than merely tolerated: they are not a login, they are what makes nginx the
    only route to a terminal, and an auth-off multi-user deployment is exactly
    the one with nothing else in the way. They live in the deploy `.env`, which
    is why `.env.auth` still must not come into being."""

    def _unexpected(*args, **kwargs):
        raise AssertionError("auth provisioning must not run with auth.method: none")

    monkeypatch.setattr(provision, "ensure_auth_credentials", _unexpected)
    monkeypatch.setattr(provision, "ensure_auth_session_secrets", _unexpected)
    (tmp_path / ".gitignore").write_text(".env\n", encoding="utf-8")

    with caplog.at_level("WARNING"):
        _run_preflight(monkeypatch, tmp_path, _auth_config("none"))

    assert not (tmp_path / AUTH_ENV_FILENAME).exists()
    assert AUTH_ENV_FILENAME not in caplog.text
    stored = parse_dotenv_file(tmp_path / ENV_LOCAL_FILENAME)
    assert stored[f"{TERMINAL_SECRET_VAR_PREFIX}ALICE"]
    assert stored[f"{TERMINAL_SECRET_VAR_PREFIX}BOB"]


def test_preflight_provisions_on_first_run_then_is_idempotent(monkeypatch, tmp_path):
    """End to end on a real project root: the first deploy establishes every
    hash and both signing secrets; the second changes nothing — byte-identical
    ``.env.auth``, so the re-rendered digest label is unchanged too and a no-op
    redeploy recreates nothing."""
    config = _auth_config("password", users=("alice", "bob-2"))

    _run_preflight(monkeypatch, tmp_path, config)

    env_auth = tmp_path / AUTH_ENV_FILENAME
    stored = parse_dotenv_file(env_auth)
    assert stored[f"{PW_HASH_VAR_PREFIX}ALICE"]
    assert stored[f"{PW_HASH_VAR_PREFIX}BOB_2"]
    assert all(stored[var] for var in SESSION_SECRET_VARS)

    before = env_auth.read_text(encoding="utf-8")
    _run_preflight(monkeypatch, tmp_path, config)

    assert env_auth.read_text(encoding="utf-8") == before


def test_preflight_in_oidc_mode_creates_env_auth_with_secrets_and_no_hashes(monkeypatch, tmp_path):
    """oidc mode still has to WRITE .env.auth: the sidecar's compose service
    declares `env_file: .env.auth`, so `compose up` hard-fails outright when the
    file is absent — an oidc stack could not start at all. What it must not
    contain is password hashes: oidc authenticates at the IdP, and minting
    passwords nobody will ever type would put credentials on disk for nothing."""
    _run_preflight(monkeypatch, tmp_path, _auth_config("oidc", users=("alice", "bob")))

    env_auth = tmp_path / AUTH_ENV_FILENAME
    assert env_auth.is_file()
    stored = parse_dotenv_file(env_auth)
    assert all(stored[var] for var in SESSION_SECRET_VARS)
    assert not [var for var in stored if var.startswith(PW_HASH_VAR_PREFIX)]


def test_preflight_does_not_swallow_a_roster_that_cannot_be_keyed(monkeypatch, tmp_path):
    """`ensure_auth_credentials` raises (writing nothing) when two usernames
    normalize onto one credential variable — they would share a password, so one
    operator's credentials would open the other's terminal. Deploy never runs
    lint, so that raise IS the abort: the preflight must let it propagate."""
    config = _auth_config("password", users=("alice-b", "alice_b"))

    with pytest.raises(RuntimeError, match="one credential variable"):
        _run_preflight(monkeypatch, tmp_path, config)

    assert not (tmp_path / AUTH_ENV_FILENAME).exists()


@pytest.mark.skipif(running_as_root, reason="root ignores the read-only mode this test relies on")
def test_preflight_gate_raises_naming_every_user_left_without_a_hash(monkeypatch, tmp_path):
    """The post-mint invariant: with .env.auth unwritable no password hash can
    be established, so the deploy aborts HERE — before any compose invocation —
    naming each password-mode roster user, rather than bringing up terminals
    nobody can log into."""
    env_auth = tmp_path / AUTH_ENV_FILENAME
    env_auth.write_text("# pre-existing\n", encoding="utf-8")
    os.chmod(env_auth, 0o400)
    try:
        with pytest.raises(RuntimeError) as excinfo:
            _run_preflight(monkeypatch, tmp_path, _auth_config("password", users=("alice", "bob")))
    finally:
        os.chmod(env_auth, 0o600)

    message = str(excinfo.value)
    assert "alice" in message
    assert "bob" in message
    assert AUTH_ENV_FILENAME in message
    assert "auth.method: password" in message


@pytest.mark.skipif(running_as_root, reason="root ignores the read-only mode this test relies on")
def test_preflight_gate_raises_naming_missing_secret_vars_in_oidc_mode(monkeypatch, tmp_path):
    """A signing secret is required in EVERY method, so an unwritable .env.auth
    aborts an oidc deploy too, naming the variables. No user is named: oidc
    provisions no password hash in the first place, and refusing over one would
    block a deployment that would have worked."""
    project_root = tmp_path / "proj"
    project_root.mkdir()
    os.chmod(project_root, 0o500)  # nothing can be created inside it
    try:
        with pytest.raises(RuntimeError) as excinfo:
            _run_preflight(monkeypatch, project_root, _auth_config("oidc", users=("alice",)))
    finally:
        os.chmod(project_root, 0o700)

    message = str(excinfo.value)
    for var in SESSION_SECRET_VARS:
        assert var in message
    assert "alice" not in message


@pytest.mark.parametrize(
    "gitignore",
    [
        "# nothing\n",
        ".env\n.env.production\n",
        "!.env.auth\n",
        # git resolves a path against the LAST matching pattern, so this file
        # is TRACKED despite the earlier glob — the warning must still fire.
        ".env*\n!.env.auth\n",
    ],
)
def test_preflight_warns_when_gitignore_does_not_cover_env_auth(
    monkeypatch, tmp_path, caplog, gitignore
):
    """Projects scaffolded before auth existed ignore .env but not .env.auth —
    and gitignore matches literal names, so .env does not cover it. Warn (never
    block) that a file about to hold hashes and signing secrets is committable."""
    _stub_clean_provisioning(monkeypatch, tmp_path)
    (tmp_path / ".gitignore").write_text(gitignore, encoding="utf-8")

    with caplog.at_level("WARNING"):
        _run_preflight(monkeypatch, tmp_path, _auth_config("password"))  # warn-only: no raise

    assert AUTH_ENV_FILENAME in caplog.text
    assert ".gitignore" in caplog.text


@pytest.mark.parametrize(
    "gitignore",
    [".env.auth\n", "/.env.auth\n", ".env*\n", "!.env.auth\n.env.auth\n"],
)
def test_preflight_does_not_warn_when_gitignore_covers_env_auth(
    monkeypatch, tmp_path, caplog, gitignore
):
    """A literal entry, a root-anchored one, or a glob that matches it all count
    as covered — the warning must not become background noise."""
    _stub_clean_provisioning(monkeypatch, tmp_path)
    (tmp_path / ".gitignore").write_text(gitignore, encoding="utf-8")

    with caplog.at_level("WARNING"):
        _run_preflight(monkeypatch, tmp_path, _auth_config("password"))

    assert AUTH_ENV_FILENAME not in caplog.text


def test_preflight_does_not_warn_without_a_gitignore_at_all(monkeypatch, tmp_path, caplog):
    """No .gitignore is ordinarily a root nobody commits from; warning there
    would fire on every deploy about a risk that does not exist."""
    _stub_clean_provisioning(monkeypatch, tmp_path)

    with caplog.at_level("WARNING"):
        _run_preflight(monkeypatch, tmp_path, _auth_config("password"))

    assert AUTH_ENV_FILENAME not in caplog.text


# ---------------------------------------------------------------------------
# Auth sidecar image: the registry-mode name and the local-mode build
# ---------------------------------------------------------------------------


def _sidecar_config(image_source: str, *, auth_image=None, method="password") -> dict:
    """A config in `image_source` mode, with auth.image only when given."""
    config = _auth_config(method, users=("alice",), auth_image=auth_image)
    config["modules"]["web_terminals"]["image_source"] = image_source
    return config


def test_registry_mode_without_auth_image_or_registry_url_fails_preflight(monkeypatch, tmp_path):
    """Registry mode builds nothing locally, and with neither `auth.image` nor
    `registry.url` the sidecar has no name to pull — so the deploy aborts here,
    naming both keys, instead of dying at `pull` on a `:local` tag no registry has."""
    _stub_clean_provisioning(monkeypatch, tmp_path)

    with pytest.raises(RuntimeError, match=r"registry\.url .*auth\.image"):
        _run_preflight(monkeypatch, tmp_path, _sidecar_config("registry"))


def test_registry_mode_with_registry_url_needs_no_auth_image(monkeypatch, tmp_path):
    """The sidecar is named under `registry.url` like the terminal images."""
    _stub_clean_provisioning(monkeypatch, tmp_path)
    config = _sidecar_config("registry")
    config["registry"] = {"url": "reg.example/osprey"}

    _run_preflight(monkeypatch, tmp_path, config)


def _unset_image_tag_config(monkeypatch) -> dict:
    """A registry-mode config whose `image_tag` names an unset variable."""
    monkeypatch.delenv("OSPREY_IMAGE_TAG", raising=False)
    config = _sidecar_config("registry")
    config["registry"] = {"url": "reg.example/osprey"}
    config["modules"]["web_terminals"]["image_tag"] = "${OSPREY_IMAGE_TAG}"
    return config


def test_registry_mode_preflight_refuses_an_unset_image_tag_variable_before_any_mint(
    monkeypatch, tmp_path
):
    """A tag that would render tagless image refs is refused before the image
    build and before any credential is minted."""
    # Arrange
    _stub_clean_provisioning(monkeypatch, tmp_path)
    minted: list[object] = []
    monkeypatch.setattr(
        provision,
        "ensure_auth_credentials",
        lambda *args, **kwargs: minted.append(args),
    )
    config = _unset_image_tag_config(monkeypatch)

    # Act / Assert
    with pytest.raises(ValueError, match=r"OSPREY_IMAGE_TAG is not set"):
        _run_preflight(monkeypatch, tmp_path, config)
    assert minted == []


def test_preflight_report_lists_an_unset_image_tag_variable(monkeypatch, tmp_path):
    """The collected report names the same refusal the gate raises."""
    # Arrange
    config = _unset_image_tag_config(monkeypatch)

    # Act
    problems = provision.web_terminal_preflight_report(config, repo_root=tmp_path)[0]

    # Assert
    assert any("OSPREY_IMAGE_TAG is not set" in problem for problem, _remedy in problems)


def test_registry_mode_with_auth_image_passes_preflight(monkeypatch, tmp_path):
    _stub_clean_provisioning(monkeypatch, tmp_path)

    _run_preflight(
        monkeypatch, tmp_path, _sidecar_config("registry", auth_image="reg/osprey-auth:1.2.3")
    )


def test_local_mode_needs_no_auth_image_at_preflight(monkeypatch, tmp_path):
    """Local mode produces the tag itself, so the key is optional there."""
    _stub_clean_provisioning(monkeypatch, tmp_path)
    monkeypatch.setattr(provision, "verify_renders", lambda *a, **kw: None)
    monkeypatch.setattr(provision, "resolve_cards", lambda *a, **kw: [])

    _run_preflight(monkeypatch, tmp_path, _sidecar_config("local"))


def test_auth_method_none_needs_no_auth_image(monkeypatch, tmp_path):
    """With authentication off no sidecar service is rendered at all, so a
    registry deploy that never opted in must not be asked for an image."""
    _stub_clean_provisioning(monkeypatch, tmp_path)

    _run_preflight(monkeypatch, tmp_path, _sidecar_config("registry", method="none"))


def _capture_build(monkeypatch):
    recorded: list[list[str]] = []

    def _fake_run(cmd, **kwargs):
        recorded.append(list(cmd))
        return completed()

    # Stubbed at `run_captured`, not at `subprocess.run`: the sidecar build is
    # watched (`on_line=`), and a watched capture reads its child through a pipe
    # rather than writing it straight to the spool — so a `subprocess.run` stub
    # would be walked straight past and this test would run a real build.
    monkeypatch.setattr(provision, "run_captured", _fake_run)
    monkeypatch.setattr(provision, "get_runtime_command", lambda config=None: ["podman", "compose"])
    return recorded


def test_local_mode_builds_the_auth_image_the_compose_overlay_references(monkeypatch, tmp_path):
    """The tag, the context and the ownership label in one place: compose
    declares the sidecar with an `image:` and no `build:` block, so this is its
    only producer — and the tag must be exactly what the overlay renders."""
    monkeypatch.chdir(tmp_path)
    recorded = _capture_build(monkeypatch)

    provision.build_auth_sidecar_image(_sidecar_config("local"), False, {})

    assert len(recorded) == 1
    cmd = recorded[0]
    context_dir = tmp_path / provision.AUTH_BUILD_CONTEXT
    assert cmd[:4] == ["podman", "build", "-t", "als_controls-auth:local"]
    assert cmd[-1] == str(context_dir)
    assert "-f" in cmd and cmd[cmd.index("-f") + 1] == str(context_dir / "Dockerfile")
    # OSPREY_PROJECT_NAME is what stamps com.osprey.project on the image, the
    # ownership label `nuke` verifies before removing a tag.
    assert any(arg.startswith("OSPREY_PROJECT_NAME=") and arg.split("=", 1)[1] for arg in cmd)
    assert any(arg.startswith("OSPREY_VERSION=") and arg.split("=", 1)[1] for arg in cmd)
    assert "OSPREY_DEV=1" not in cmd
    # The context is materialized from the bundled template package, including
    # the .dockerignore the Dockerfile COPYs as its guaranteed glob sibling.
    assert (context_dir / "Dockerfile").is_file()
    assert (context_dir / ".dockerignore").is_file()


def test_local_mode_dev_build_of_the_auth_image_passes_the_dev_build_arg(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    recorded = _capture_build(monkeypatch)
    monkeypatch.setattr(provision, "_stage_dev_wheel_for_context", lambda out_dir, dev: True)

    provision.build_auth_sidecar_image(_sidecar_config("local"), True, {})

    assert "OSPREY_DEV=1" in recorded[0]


@pytest.mark.parametrize(
    "mode",
    [
        # auth.image pins an externally supplied image; building over that pin
        # would produce a tag nothing references.
        pytest.param("local", id="local-mode"),
        pytest.param("registry", id="registry-mode"),
    ],
)
def test_a_pinned_auth_image_is_never_built_locally(monkeypatch, tmp_path, mode):
    monkeypatch.chdir(tmp_path)
    recorded = _capture_build(monkeypatch)

    provision.build_auth_sidecar_image(_sidecar_config(mode, auth_image="reg/auth:1"), False, {})

    assert recorded == []


def test_auth_method_none_builds_no_auth_image_locally(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    recorded = _capture_build(monkeypatch)

    provision.build_auth_sidecar_image(_sidecar_config("local", method="none"), False, {})

    assert recorded == []


# ---------------------------------------------------------------------------
# Web-stack invocations: pull scoping and the force-recreate primitive
# ---------------------------------------------------------------------------


def _stub_web_stack(monkeypatch, tmp_path):
    """Neuter every collaborator of deploy_up_web_terminals and capture argv."""
    monkeypatch.chdir(tmp_path)
    recorded: list[list[str]] = []

    def _fake_run(cmd, **kwargs):
        recorded.append(list(cmd))
        return completed()

    scoped(monkeypatch, provision, "subprocess", run=_fake_run)
    scoped(monkeypatch, "osprey.deployment.subprocess_capture", "subprocess", run=_fake_run)
    monkeypatch.setattr(provision, "get_runtime_command", lambda config=None: ["docker", "compose"])
    monkeypatch.setattr(provision, "runtime_env", lambda config, env, **kw: dict(env))
    monkeypatch.setattr(provision, "write_web_terminal_artifacts", lambda config, dest_dir=".": [])
    monkeypatch.setattr(provision, "ensure_env_production", lambda config, root: None)
    monkeypatch.setattr(provision, "resolve_cards", lambda *a, **kw: [])
    monkeypatch.setattr(provision, "verify_renders", lambda *a, **kw: None)
    monkeypatch.setattr(provision, "build_render_images", lambda *a, **kw: None)
    monkeypatch.setattr(provision, "build_auth_sidecar_image", lambda *a, **kw: None)
    monkeypatch.setattr(provision, "_reconcile_web_stack_recreates", lambda *a, **kw: None)
    monkeypatch.setattr(provision, "enable_linger", lambda *a, **kw: None)
    monkeypatch.setattr(provision, "seed_user_containers", lambda *a, **kw: None)
    monkeypatch.setattr(provision, "run_verify_script", lambda *a, **kw: None)
    monkeypatch.setattr(provision, "warn_if_web_stack_unreachable", lambda *a, **kw: None)
    return recorded


def test_local_mode_web_stack_never_pulls_the_local_auth_image(monkeypatch, tmp_path):
    """`compose pull` hard-fails on a tag no registry can serve, and the
    sidecar's local tag is exactly that — so local mode's web stack must issue
    no pull at all, which is what keeps the locally built image out of it."""
    recorded = _stub_web_stack(monkeypatch, tmp_path)

    provision.deploy_up_web_terminals(_sidecar_config("local"), [], False, {}, [])

    assert not any("pull" in cmd for cmd in recorded)
    assert any(cmd[-2:] == ["up", "-d"] for cmd in recorded)


def test_deploy_up_web_terminals_force_recreates_nginx(monkeypatch, tmp_path):
    """The build stage regenerates ``build/`` from scratch (rmtree + render),
    so a running nginx's file bind mounts (nginx.conf, landing.html) point at
    the PREVIOUS render's inodes. ``nginx -s reload`` re-reads the dead inode
    (native Linux) or fails outright (Docker Desktop's VirtioFS unlinks it, so
    the landing page 404s and the healthcheck flips unhealthy) — only a
    recreate rebinds the mounts to the fresh files. Scoped to the nginx
    service: the rest of the stack is `up -d`'s to reconcile."""
    recorded = _stub_web_stack(monkeypatch, tmp_path)

    provision.deploy_up_web_terminals(_sidecar_config("local"), [], False, {}, [])

    assert any(cmd[-4:] == ["up", "-d", "--force-recreate", "nginx"] for cmd in recorded), recorded


def test_registry_mode_web_stack_still_pulls(monkeypatch, tmp_path):
    """Registry mode's sidecar image is a published one (preflight required
    auth.image), so it belongs in the pull like every other web-stack image."""
    recorded = _stub_web_stack(monkeypatch, tmp_path)

    provision.deploy_up_web_terminals(
        _sidecar_config("registry", auth_image="reg/auth:1"), [], False, {}, []
    )

    assert any("pull" in cmd for cmd in recorded)


def test_local_mode_builds_the_auth_image_before_any_compose_invocation(monkeypatch, tmp_path):
    """Ordering is the point: compose `up` on an unbuilt local tag fails with an
    opaque 'no such image'."""
    order: list[str] = []
    recorded = _stub_web_stack(monkeypatch, tmp_path)
    monkeypatch.setattr(
        provision, "build_auth_sidecar_image", lambda *a, **kw: order.append("build")
    )

    def _fake_run(cmd, **kwargs):
        recorded.append(list(cmd))
        order.append("compose")
        return completed()

    scoped(monkeypatch, provision, "subprocess", run=_fake_run)
    scoped(monkeypatch, "osprey.deployment.subprocess_capture", "subprocess", run=_fake_run)

    provision.deploy_up_web_terminals(_sidecar_config("local"), [], False, {}, [])

    assert order[0] == "build"


def test_force_recreate_auth_sidecar_targets_only_the_sidecar_service(monkeypatch, tmp_path):
    """env_file content is baked in at container creation, so only a recreate
    puts a changed .env.auth in force — scoped to the `auth` service, because
    recreating the whole stack would bounce every live terminal."""
    monkeypatch.chdir(tmp_path)
    _write_web_compose(tmp_path, "services: {}\n")
    recorded: list[dict] = []

    def _fake_run(cmd, **kwargs):
        recorded.append({"cmd": list(cmd), "env": kwargs.get("env")})
        return completed()

    scoped(monkeypatch, provision, "subprocess", run=_fake_run)
    scoped(monkeypatch, "osprey.deployment.subprocess_capture", "subprocess", run=_fake_run)
    monkeypatch.setattr(provision, "get_runtime_command", lambda config=None: ["podman", "compose"])
    # The pre-recreate render is pinned by its own tests below; this one is
    # about the compose argv, so keep the stub config renderable-free.
    monkeypatch.setattr(provision, "write_web_terminal_artifacts", lambda *a, **k: [])

    provision.force_recreate_auth_sidecar(
        {"project_name": "myproj"}, ["--env-file", ".env"], env={"X": "1"}
    )

    assert len(recorded) == 1
    assert recorded[0]["cmd"] == [
        "podman",
        "compose",
        # The pinned base, identical to the `up` that created the stack.
        "--project-directory",
        str(tmp_path),
        "-f",
        str(tmp_path / "build" / "docker-compose.web.yml"),
        "--env-file",
        ".env",
        "up",
        "-d",
        "--force-recreate",
        "auth",
    ]
    # Same COMPOSE_PROJECT_NAME pin as the `up` that created the stack —
    # without it compose would address a different project entirely.
    assert recorded[0]["env"]["COMPOSE_PROJECT_NAME"] == "myproj"


def test_force_recreate_auth_sidecar_rerenders_before_the_recreate(monkeypatch, tmp_path):
    """Every caller of this primitive (passwd/decommission/prune) mutates
    .env.auth AFTER the last render, so the compose file's digest label
    describes the file's previous content. The recreate must run against a
    freshly-digested compose file, or the created container carries a label
    that is not the digest of the env it baked — costing a spurious bounce at
    the next deploy, and masking a byte-exact revert from the label diff."""
    monkeypatch.chdir(tmp_path)
    _write_web_compose(tmp_path, "services: {}\n")
    order: list[str] = []
    monkeypatch.setattr(
        provision,
        "write_web_terminal_artifacts",
        lambda config, dest_dir=".": order.append("render") or [],
    )

    def _fake_run(cmd, **kwargs):  # noqa: ARG001 - subprocess.run's argv, the rest in **kwargs
        order.append("recreate")
        return completed()

    scoped(monkeypatch, provision, "subprocess", run=_fake_run)
    scoped(monkeypatch, "osprey.deployment.subprocess_capture", "subprocess", run=_fake_run)
    monkeypatch.setattr(provision, "get_runtime_command", lambda config=None: ["podman", "compose"])

    provision.force_recreate_auth_sidecar({"project_name": "myproj"}, [])

    assert order == ["render", "recreate"]


def test_force_recreate_auth_sidecar_still_recreates_when_the_render_fails(
    monkeypatch, tmp_path, caplog
):
    """The render is a label-hygiene step; the recreate is the security step
    (it puts a credential purge into force). A render failure must degrade to
    a warning + stale label, never to a skipped recreate."""
    monkeypatch.chdir(tmp_path)
    _write_web_compose(tmp_path, "services: {}\n")
    recreated: list[list[str]] = []

    def _failing_render(_config, _dest_dir="."):
        raise ValueError("unrenderable config")

    monkeypatch.setattr(provision, "write_web_terminal_artifacts", _failing_render)

    def _fake_run(cmd, **kwargs):
        recreated.append(list(cmd))
        return completed()

    scoped(monkeypatch, provision, "subprocess", run=_fake_run)
    scoped(monkeypatch, "osprey.deployment.subprocess_capture", "subprocess", run=_fake_run)
    monkeypatch.setattr(provision, "get_runtime_command", lambda config=None: ["podman", "compose"])

    with caplog.at_level("WARNING"):
        provision.force_recreate_auth_sidecar({"project_name": "myproj"}, [])

    assert len(recreated) == 1 and "--force-recreate" in recreated[0]
    assert "Could not re-render" in caplog.text


def test_deploy_up_web_terminals_renders_the_artifacts_before_any_web_stack_compose_invocation(
    monkeypatch, tmp_path
):
    """Ordering is what makes the digest label trustworthy: the render digests
    `.env.auth` into the sidecar's service definition, so it must run before
    the web stack's `up -d` — that `up` is what compares definitions and
    recreates the sidecar after any content change (mint or hand-edit)."""
    order: list[str] = []
    _stub_web_stack(monkeypatch, tmp_path)
    monkeypatch.setattr(
        provision,
        "write_web_terminal_artifacts",
        lambda config, dest_dir=".": order.append("render") or [],
    )

    def _fake_run(cmd, **kwargs):  # noqa: ARG001 - subprocess.run's argv, the rest in **kwargs
        order.append("compose")
        return completed()

    scoped(monkeypatch, provision, "subprocess", run=_fake_run)
    scoped(monkeypatch, "osprey.deployment.subprocess_capture", "subprocess", run=_fake_run)

    provision.deploy_up_web_terminals(
        _sidecar_config("registry", auth_image="reg/auth:1"), [], False, {}, []
    )

    assert order[0] == "render"
    assert "compose" in order


def test_force_recreate_auth_sidecar_is_a_warning_not_a_failure_without_a_stack(
    monkeypatch, tmp_path, caplog
):
    """Nothing was ever deployed from this root: there is no container to
    recreate, and raising would turn that into a deploy error."""
    monkeypatch.chdir(tmp_path)

    def _unexpected_run(cmd, **kwargs):
        raise AssertionError(f"unexpected subprocess.run: {cmd}")

    scoped(monkeypatch, provision, "subprocess", run=_unexpected_run)

    with caplog.at_level("WARNING"):
        provision.force_recreate_auth_sidecar({"project_name": "myproj"}, [])

    assert "docker-compose.web.yml" in caplog.text


# ---------------------------------------------------------------------------
# preflight_web_terminals -- the Bash/launch-token conflict gate
#
# The guard also lives at the render seam (tests/.../test_artifacts.py), which is
# what covers the lifecycle re-render paths that never reach a preflight. What
# only THIS placement can give is timing: the refusal has to land before
# `ensure_env_production`, or a doomed deploy has already paid for the project
# image build and minted -- and printed -- credentials for a stack that will
# never come up. A regression that dropped this call would leave the render-seam
# tests green, so it needs its own assertion.
# ---------------------------------------------------------------------------


def _render_project(root: Path, name: str, *, writes: bool, denies_bash: bool) -> str:
    """Write a render project under *root*; return its relative project_path.

    Every project here runs the bluesky server, spelled out rather than left to
    a default: the server is opt-in in the registry, so a project that omits the
    key runs no server and can never hold the launch token. `writes` alone is
    what moves a project across the tier boundary.
    """
    import json

    import yaml

    project_dir = root / "profiles" / name
    (project_dir / ".claude").mkdir(parents=True)
    (project_dir / "config.yml").write_text(
        yaml.safe_dump(
            {
                "project_name": name,
                "control_system": {"writes": "allowed" if writes else "never"},
                "claude_code": {"servers": {"bluesky": {"enabled": True}}},
            }
        ),
        encoding="utf-8",
    )
    # The template's own `deny_defaults`, verbatim — what a rendered project really
    # ships. These rosters run `auth.method: none`, and the open-mode gate refuses
    # a render that does not deny the whole host-network egress set, so a shorter
    # list here would refuse every one of these tests for the wrong reason.
    deny = [entry for entry in DENY_DEFAULTS if denies_bash or entry != "Bash"]
    (project_dir / ".claude" / "settings.json").write_text(
        json.dumps({"permissions": {"deny": deny}}), encoding="utf-8"
    )
    return f"profiles/{name}"


def _render_roster_config(root: Path, *, denies_bash: bool) -> dict:
    """A registry-mode roster whose single render both enables writes and runs bluesky."""
    return {
        "project_name": "demo-project",
        "modules": {
            "web_terminals": {
                "users": [{"name": "alice", "index": 0, "tier": "readwrite"}],
                "default_tier": "readwrite",
                "auth": {"method": "none"},
                "renders": {
                    "readwrite": {
                        "kind": "tier",
                        "project": "rw",
                        "project_path": _render_project(
                            root, "rw", writes=True, denies_bash=denies_bash
                        ),
                    }
                },
            }
        },
    }


def test_preflight_refuses_a_bash_permitting_launch_token_render(monkeypatch, tmp_path):
    """The fail-fast gate: an entitled render shipping no shell deny stops the
    deploy in seconds, naming the render.

    `ensure_env_production` is deliberately NOT stubbed here. It raises on this
    root too, so demanding specifically a `BashLaunchTokenConflictError` proves
    the conflict is what the operator is told about — a guard moved below it
    would surface the wrong error and fail this test.
    """
    monkeypatch.chdir(tmp_path)
    config = _render_roster_config(tmp_path, denies_bash=False)

    with pytest.raises(BashLaunchTokenConflictError) as excinfo:
        provision.preflight_web_terminals(config)

    assert "readwrite" in str(excinfo.value)


def test_preflight_refuses_before_any_credential_is_minted(monkeypatch, tmp_path):
    """THE reason this placement exists. `preflight_web_terminals`' docstring
    commits to not writing (and printing) passwords for a stack that never comes
    up; the conflict refusal has to sit ahead of `ensure_env_production` to honour
    that, not merely somewhere in the function."""
    monkeypatch.chdir(tmp_path)
    reached: list[str] = []
    monkeypatch.setattr(
        provision, "ensure_env_production", lambda config, root: reached.append("env_production")
    )
    monkeypatch.setattr(
        provision, "_provision_auth_secrets", lambda wt, root: reached.append("auth_secrets")
    )

    with pytest.raises(BashLaunchTokenConflictError):
        provision.preflight_web_terminals(_render_roster_config(tmp_path, denies_bash=False))

    assert reached == []


def test_preflight_refuses_a_registry_roster_with_no_catalog_before_any_mint(monkeypatch, tmp_path):
    """A registry deployment with no renders projection names no project for its
    terminals; the preflight refuses it first, before any gate or credential."""
    monkeypatch.chdir(tmp_path)
    reached: list[str] = []
    for step in ("check_bash_launch_token_conflict", "check_open_mode_requirements"):
        monkeypatch.setattr(provision, step, lambda *a, _s=step, **k: reached.append(_s))
    monkeypatch.setattr(
        provision, "ensure_env_production", lambda config, root: reached.append("env_production")
    )
    monkeypatch.setattr(
        provision, "_provision_auth_secrets", lambda wt, root: reached.append("auth_secrets")
    )
    config = _auth_config("password")
    web_terminals = config["modules"]["web_terminals"]
    del web_terminals["renders"]
    del web_terminals["default_tier"]

    with pytest.raises(ValueError, match=re.escape(RENDER_CATALOG_REQUIRED)):
        provision.preflight_web_terminals(config)

    assert reached == []


# ---------------------------------------------------------------------------
# preflight_web_terminals -- the OPEN-mode egress gate
#
# The twin of the block above, and pinned in the same two places for the same
# reason: the render seam's tests cover WHAT is refused, and only this placement
# can cover WHEN. The gate sits immediately after the Bash guard and ahead of
# `ensure_env_production`, so an open deployment whose renders can reach its own
# terminals is refused before the image build and before a credential is minted.
# ---------------------------------------------------------------------------


def _egress_permitting_roster_config(root: Path, *, lift: str = "WebFetch") -> dict:
    """The same open roster, whose render denies the shell but ships one web tool.

    `denies_bash=True` deliberately: the Bash/launch-token guard runs first and
    would refuse this roster on its own terms, and a test that let it fire would
    pin the placement of the wrong guard. What is left for the open-mode gate is
    a single lifted egress entry.
    """
    import json

    config = _render_roster_config(root, denies_bash=True)
    (root / "profiles" / "rw" / ".claude" / "settings.json").write_text(
        json.dumps({"permissions": {"deny": [entry for entry in DENY_DEFAULTS if entry != lift]}}),
        encoding="utf-8",
    )
    return config


def test_preflight_refuses_an_egress_permitting_render_under_open_mode(monkeypatch, tmp_path):
    """The fail-fast gate for the open posture: a render that still holds one
    web tool stops the deploy in seconds, naming the render and the entry.

    `ensure_env_production` is deliberately NOT stubbed, exactly as in the Bash
    twin above. It raises on this root too, so demanding specifically an
    `OpenModeEgressError` proves the egress refusal is what the operator is told
    about — a gate moved below it would surface the wrong error here."""
    monkeypatch.chdir(tmp_path)

    with pytest.raises(OpenModeEgressError) as excinfo:
        provision.preflight_web_terminals(_egress_permitting_roster_config(tmp_path))

    message = str(excinfo.value)
    assert "'readwrite'" in message
    assert "'WebFetch'" in message


def test_preflight_refuses_the_open_deployment_before_any_credential_is_minted(
    monkeypatch, tmp_path
):
    """The reason this gate sits where it does rather than merely somewhere in
    the function. Open mode's remedy is often "turn auth on", which is exactly
    the deployment whose passwords must not already have been minted and printed
    for a stack that never comes up."""
    monkeypatch.chdir(tmp_path)
    reached: list[str] = []
    monkeypatch.setattr(
        provision, "ensure_env_production", lambda config, root: reached.append("env_production")
    )
    monkeypatch.setattr(
        provision, "_provision_auth_secrets", lambda wt, root: reached.append("auth_secrets")
    )

    with pytest.raises(OpenModeEgressError):
        provision.preflight_web_terminals(_egress_permitting_roster_config(tmp_path))

    assert reached == []


def test_preflight_passes_a_render_that_denies_the_whole_egress_set(monkeypatch, tmp_path):
    """The negative control for both render guards: the entitled render shipping
    the full deny list (shell deny included) clears the Bash/launch-token gate
    and the open-mode egress gate, so neither guard can be passing by refusing
    every deployment."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(provision, "ensure_env_production", lambda config, root: None)

    provision.preflight_web_terminals(_render_roster_config(tmp_path, denies_bash=True))


# ---------------------------------------------------------------------------
# Open mode requires the render the gate reads -- in BOTH image-source modes
#
# `check_open_mode_requirements` reads each render's rendered
# `.claude/settings.json` and fails closed on one it cannot read. On a pull-only
# host nothing renders those projects, so without this every registry-mode open
# deployment met a refusal whose remedy could not clear it. The render problem is
# reported first so the operator meets the one thing they can act on.
# ---------------------------------------------------------------------------


def _registry_open_repo(root: Path, *, rendered: bool) -> dict:
    """A registry-mode, open deployment repo; its one rendered or not."""
    import json

    import yaml

    (root / "tiers").mkdir(parents=True, exist_ok=True)
    (root / "profile.yml").write_text("name: Facility\n", encoding="utf-8")
    (root / ".env").write_text("ANTHROPIC_API_KEY=sk-facility\n", encoding="utf-8")
    (root / "tiers" / "operator.yml").write_text("name: operator\n", encoding="utf-8")
    if rendered:
        # Both copies a build leaves behind: the flat host render the catalog
        # names, and the container repo its image is built from.
        project = root / "build" / "op"
        context = root / "build" / ".image" / "op" / "build"
        (project / ".claude").mkdir(parents=True)
        context.mkdir(parents=True)
        for directory in (project, context):
            (directory / "config.yml").write_text(
                yaml.safe_dump({"project_name": "op"}), encoding="utf-8"
            )
            (directory / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
        (project / ".claude" / "settings.json").write_text(
            json.dumps({"permissions": {"deny": list(DENY_DEFAULTS)}}), encoding="utf-8"
        )
    return {
        "project_name": "demo-project",
        "modules": {
            "web_terminals": {
                "enabled": True,
                "image_source": "registry",
                "auth": {"method": "none"},
                "users": [{"name": "alice", "index": 0, "tier": "operator"}],
                "default_tier": "operator",
                "renders": {
                    "operator": {
                        "kind": "tier",
                        "project": "op",
                        "project_path": "build/op",
                    }
                },
            }
        },
    }


def test_an_open_registry_deployment_is_asked_for_the_render_the_gate_reads(monkeypatch, tmp_path):
    """The dead end this closes. Registry mode renders nothing on this host, and
    the gate fails closed on the artifact it cannot read — so the operator was
    told to restore deny entries in files that are not there, and no rebuild or
    re-pull could clear it. The render requirement comes FIRST, and the refusal
    that follows names the missing render rather than four entries."""
    root = tmp_path.resolve()
    monkeypatch.chdir(root)

    findings, _advisories = provision.web_terminal_preflight_report(
        _registry_open_repo(root, rendered=False), repo_root=root
    )

    problems = [problem for problem, _remedy in findings]
    assert any(
        "has no rendered project at build/op" in problem and "osprey build" in problem
        for problem in problems
    )
    assert any(
        "'operator' has no rendered .claude/settings.json on this host" in problem
        for problem in problems
    )


def test_a_rendered_registry_deployment_still_starts_open(monkeypatch, tmp_path):
    """The counterfactual that keeps the requirement honest: a registry-mode open
    deployment whose renders ARE rendered here, denying the whole egress set,
    draws no finding at all. The cost of gating on a shipped artifact is one
    `osprey build`, not the end of open registry deployments."""
    root = tmp_path.resolve()
    monkeypatch.chdir(root)

    findings, _advisories = provision.web_terminal_preflight_report(
        _registry_open_repo(root, rendered=True), repo_root=root
    )

    assert findings == []


def test_a_walled_registry_deployment_is_not_asked_for_a_render(monkeypatch, tmp_path):
    """The scope of the requirement, pinned. Only OPEN mode reads a rendered
    artifact to decide whether a start is safe; a token or password deployment
    on a pull-only host has nothing here to render and must not be told to."""
    root = tmp_path.resolve()
    monkeypatch.chdir(root)
    config = _registry_open_repo(root, rendered=False)
    config["modules"]["web_terminals"]["auth"] = {"method": "token"}

    assert provision.render_problem(config, root) is None


def _seeded_password_repo(root: Path, *, fqdn: str) -> dict:
    """A registry-mode password deployment whose profile publishes alice's password."""
    (root / "profile.yml").write_text(
        "name: demo\n"
        "config:\n"
        "  modules.web_terminals:\n"
        "    users:\n"
        "      - {name: alice, index: 0, password: demo-pw-alice}\n",
        encoding="utf-8",
    )
    return {
        "project_name": "demo-project",
        "deploy": {"fqdn": fqdn},
        "modules": {
            "web_terminals": {
                "enabled": True,
                "image_source": "registry",
                "auth": {"method": "password", "image": "reg/osprey-auth:1"},
                "tls": {
                    "enabled": True,
                    "cert": "/etc/osprey/tls/facility.crt",
                    "key": "/etc/osprey/tls/facility.key",
                },
                "users": [{"name": "alice", "index": 0}],
            }
        },
    }


def test_up_refuses_a_networked_deployment_that_keeps_a_seeded_password(monkeypatch, tmp_path):
    """A published password on a host browsers reach from elsewhere refuses the start."""
    root = tmp_path.resolve()
    monkeypatch.chdir(root)

    findings, _advisories = provision.web_terminal_preflight_report(
        _seeded_password_repo(root, fqdn="ops.example.org"), repo_root=root
    )

    assert any(
        "'alice'" in problem and "osprey users passwd alice" in problem
        for problem, _remedy in findings
    )


def test_up_starts_a_loopback_deployment_that_keeps_a_seeded_password(monkeypatch, tmp_path):
    """The demo on this machine keeps its demo logins."""
    root = tmp_path.resolve()
    monkeypatch.chdir(root)

    findings, _advisories = provision.web_terminal_preflight_report(
        _seeded_password_repo(root, fqdn="127.0.0.1"), repo_root=root
    )

    assert not any("osprey users passwd" in problem for problem, _remedy in findings)


def test_the_seeded_password_refusal_is_blocking_not_advisory(monkeypatch, tmp_path):
    """The finding refuses the start; it is never printed and walked past."""
    root = tmp_path.resolve()
    monkeypatch.chdir(root)

    _findings, advisories = provision.web_terminal_preflight_report(
        _seeded_password_repo(root, fqdn="ops.example.org"), repo_root=root
    )

    assert not any("osprey users passwd" in advisory for advisory in advisories)


def test_up_refuses_a_networked_render_from_before_the_roster_key(monkeypatch, tmp_path):
    """A start of an existing `build/` validates no profile, so the refusal of
    `env.defaults.OSPREY_AUTH_PW_<USER>` never reaches it. The `.env` line an
    older `osprey init` wrote from that default still does."""
    root = tmp_path.resolve()
    monkeypatch.chdir(root)
    config = _seeded_password_repo(root, fqdn="ops.example.org")
    (root / "profile.yml").write_text(
        "name: demo\n"
        "config:\n"
        "  modules.web_terminals:\n"
        "    users:\n"
        "      - {name: alice, index: 0}\n"
        "env:\n"
        "  defaults:\n"
        "    OSPREY_AUTH_PW_ALICE: alice\n",
        encoding="utf-8",
    )
    (root / ".env").write_text("OSPREY_AUTH_PW_ALICE=alice\n", encoding="utf-8")

    findings, advisories = provision.web_terminal_preflight_report(config, repo_root=root)

    assert any(
        "'alice'" in problem and "osprey users passwd alice" in problem
        for problem, _remedy in findings
    )
    assert not any("osprey users passwd" in advisory for advisory in advisories)


def test_preflight_with_dangerously_allow_bash_proceeds_and_says_so(monkeypatch, tmp_path, caplog):
    """The waiver must never be silent: every `osprey up` that runs under it
    prints a warning naming the key and the renders it waved through, at the
    exact point the refusal would otherwise have fired."""
    import logging

    monkeypatch.chdir(tmp_path)
    reached: list[str] = []
    monkeypatch.setattr(
        provision, "ensure_env_production", lambda config, root: reached.append("env_production")
    )
    monkeypatch.setattr(
        provision, "_provision_auth_secrets", lambda wt, root: reached.append("auth_secrets")
    )
    monkeypatch.setattr(
        provision, "_provision_terminal_secrets", lambda wt, root: reached.append("terminal")
    )
    config = _render_roster_config(tmp_path, denies_bash=False)
    # `token`, not the helper's open default: this render is missing the same
    # `Bash` deny that the open-mode egress gate refuses a deployment for, and
    # the waiver is deliberately about the launch-token refusal alone. Left
    # open, the test would fail on the other gate and prove nothing about this
    # one.
    config["modules"]["web_terminals"]["auth"] = {"method": "token"}
    config["dangerously_allow_bash"] = True

    with caplog.at_level(logging.WARNING):
        provision.preflight_web_terminals(config)

    assert reached == ["env_production", "auth_secrets", "terminal"]
    banner = [r.getMessage() for r in caplog.records if "dangerously_allow_bash" in r.getMessage()]
    assert banner, caplog.text
    assert "readwrite" in banner[0]


def test_preflight_stays_quiet_when_dangerously_allow_bash_waives_nothing(
    monkeypatch, tmp_path, caplog
):
    """The key on a conflict-free roster is inert and the banner is not printed --
    a banner with nobody named would train operators to ignore it."""
    import logging

    monkeypatch.chdir(tmp_path)
    for name in ("ensure_env_production", "_provision_auth_secrets", "_provision_terminal_secrets"):
        monkeypatch.setattr(provision, name, lambda *a, **k: None)
    config = _render_roster_config(tmp_path, denies_bash=True)
    config["dangerously_allow_bash"] = True

    with caplog.at_level(logging.WARNING):
        provision.preflight_web_terminals(config)

    assert "dangerously_allow_bash" not in caplog.text


# ---------------------------------------------------------------------------
# The control-context tree, provisioned on the web-stack `up` path
# ---------------------------------------------------------------------------

#: Where the tree lands under a stock project root: `agent_data.base_dir`
#: (`var/agent_data`) plus the writer's own state-directory name. Spelled out
#: rather than derived from the helper under test -- a test that asked the
#: production code where it wrote would agree with whatever it answered, and
#: this path is also a compose bind source the overlay spells independently.
_CONTROL_TREE_RELPATH = Path("var") / "agent_data" / "control_target"


def _dir_mode(path: Path) -> int:
    """The permission bits of *path*, setgid included."""
    import stat as stat_module

    return stat_module.S_IMODE(path.stat().st_mode)


def _up_with_roster(monkeypatch, tmp_path, roster=("alice", "bob"), config=None):
    """Run the web-stack `up` from `tmp_path` with `roster` as the resolved roster.

    Every collaborator is stubbed by `_stub_web_stack`, which also resolves an
    EMPTY roster -- so the render resolve is re-patched here, after it, to the
    names this deployment renders a terminal for.
    """
    _stub_web_stack(monkeypatch, tmp_path)
    monkeypatch.setattr(
        provision, "resolve_cards", lambda *a, **kw: [{"name": name} for name in roster]
    )
    provision.deploy_up_web_terminals(config or _sidecar_config("local"), [], False, {}, [])


def _relocated_config(base_dir: str) -> dict:
    """A web-stack config whose agent-data root is `base_dir`."""
    config = _sidecar_config("local")
    config["agent_data"] = {"base_dir": base_dir}
    return config


def _host_dir_for_mount_source(repo_root: Path, source: str) -> Path:
    """The host directory a compose bind `source` names, seen from `repo_root`.

    A relative source is anchored at the project the compose file sits in, which
    is what the runtime does with it; an absolute one names itself.
    """
    path = Path(source)
    return path if path.is_absolute() else (repo_root / source)


def test_web_stack_up_provisions_a_control_target_dir_for_every_roster_user(monkeypatch, tmp_path):
    """Each terminal's record directory is a bind source, so the deploy makes it.

    Left missing, the container runtime creates it instead -- root-owned under a
    rootful daemon -- and the terminal's dropped `osprey` process can then never
    write the record every lane and the dispatch worker read to decide whether an
    owned write is narrowed. 2770 is what the reader across uids needs: setgid so
    the record takes the directory's group, and no `other` triad so the identity
    names are not world-listable.
    """
    _up_with_roster(monkeypatch, tmp_path)

    tree = tmp_path / _CONTROL_TREE_RELPATH
    assert _dir_mode(tree) == 0o2770
    for user in ("alice", "bob"):
        assert (tree / user).is_dir(), sorted(p.name for p in tree.iterdir())
        assert _dir_mode(tree / user) == 0o2770


def test_web_stack_up_narrows_a_pre_upgrade_control_target_root_to_2770(monkeypatch, tmp_path):
    """A root that already exists is SET to 2770, not widened from what it had.

    A control_target root found on disk may carry whatever mode an umasked
    `mkdir(parents=True)` left -- typically 0755. It is the framework's, not an
    operator's, so its mode carries no intent to preserve, and merely ADDING the
    sharing bits would settle at 2775, leaving `other` able to list every
    identity in the deployment.
    """
    tree = tmp_path / _CONTROL_TREE_RELPATH
    tree.mkdir(parents=True)
    os.chmod(tree, 0o755)

    _up_with_roster(monkeypatch, tmp_path)

    assert _dir_mode(tree) == 0o2770


def test_web_stack_up_narrows_a_pre_existing_control_target_user_dir_to_2770(monkeypatch, tmp_path):
    """The same holds one level down: an existing 0755 dir is SET to 2770.

    An identity directory the record writer created for itself carries the
    deploying account's umask, and a 0755 one lets no other uid reach through it
    to the 0640 record inside -- so the deploy sets the mode rather than assuming
    whatever made the directory chose it deliberately.
    """
    alice = tmp_path / _CONTROL_TREE_RELPATH / "alice"
    alice.mkdir(parents=True)
    os.chmod(alice, 0o755)

    _up_with_roster(monkeypatch, tmp_path, roster=("alice",))

    assert _dir_mode(alice) == 0o2770


def test_web_stack_up_creates_no_control_target_dir_for_the_audit_only_sidecar(
    monkeypatch, tmp_path
):
    """The sidecar has spool and state directories but owns no control context.

    It is a fixed service identity, not a roster user: it runs no terminal, writes no
    control-context record, and the overlay binds it no record directory. A dir
    provisioned for it would be one nothing ever writes -- and the giveaway that
    this loop was driven by the spool identities instead of the roster.
    """
    _up_with_roster(monkeypatch, tmp_path, roster=("alice",))

    tree = tmp_path / _CONTROL_TREE_RELPATH
    sidecar = provision.AUTH_SIDECAR_AUDIT_IDENTITY
    assert (tmp_path / "var" / "spool" / sidecar).is_dir()
    assert not (tree / sidecar).exists()


def test_web_stack_up_provisions_no_control_target_dir_outside_the_tree(
    monkeypatch, tmp_path, caplog
):
    """A roster name that is not a username is skipped, never joined onto the tree.

    This loop turns a name into a path SEGMENT, so an unvalidated `../escape`
    would drive `mkdir` outside the control tree entirely -- and it would do so
    on the deploy path, before the render's own roster gates get to refuse the
    deployment. Skipped rather than raised, exactly as the audit-dir seam does:
    the refusal that can explain a bad username is the render's.
    """
    import logging

    with caplog.at_level(logging.WARNING):
        _up_with_roster(monkeypatch, tmp_path, roster=("../escape",))

    assert not (tmp_path / "var" / "agent_data" / "escape").exists()
    assert not (tmp_path / "var" / "escape").exists()
    # The control-context seam's OWN warning, not the audit seam's -- both run
    # over this roster and both skip it, so a message-free assertion here would
    # be satisfied by the wrong one.
    refusals = [
        record.getMessage()
        for record in caplog.records
        if "escape" in record.getMessage() and "control-context" in record.getMessage()
    ]
    assert refusals, caplog.text


def test_second_web_stack_up_leaves_the_control_target_modes_untouched(
    monkeypatch, tmp_path, caplog
):
    """Every subsequent `osprey up` re-runs this, so it has to be a no-op.

    The pass that finds 2770 already in place must neither widen it nor report a
    permission change: an operator reading the deploy output cannot tell a real
    narrowing from a line printed on every run, and a mode that drifted upward on
    re-entry would hand `other` the tree back without saying so.
    """
    import logging

    _up_with_roster(monkeypatch, tmp_path)

    with caplog.at_level(logging.INFO):
        _up_with_roster(monkeypatch, tmp_path)

    tree = tmp_path / _CONTROL_TREE_RELPATH
    assert _dir_mode(tree) == 0o2770
    assert _dir_mode(tree / "alice") == 0o2770
    changes = [
        record.getMessage()
        for record in caplog.records
        if "control-context" in record.getMessage().lower() and "->" in record.getMessage()
    ]
    assert not changes, changes


def test_web_stack_up_provisions_nothing_through_a_symlinked_control_target_root(
    monkeypatch, tmp_path, caplog
):
    """A root that is a planted link stops the roster loop, as it stops the build.

    2770 is what the cross-uid read needs and also what lets another member of
    the shared group create an entry under the tree's name. `is_dir()` follows
    links, so a loop gated on that alone would create one setgid, group-writable
    directory per roster user inside whatever the link leads to -- outside the
    tree, carrying no marker, so every reader refuses while this deploy reports
    success.
    """
    import logging

    victim = tmp_path / "operator-dir"
    victim.mkdir(mode=0o700)
    os.chmod(victim, 0o700)
    tree = tmp_path / _CONTROL_TREE_RELPATH
    tree.parent.mkdir(parents=True)
    tree.symlink_to(victim)

    with caplog.at_level(logging.WARNING):
        _up_with_roster(monkeypatch, tmp_path)

    assert _dir_mode(victim) == 0o700
    assert list(victim.iterdir()) == []
    assert tree.is_symlink(), "the planted entry is reported, not replaced"
    refusals = [
        record.getMessage()
        for record in caplog.records
        if "symlink" in record.getMessage() and str(tree) in record.getMessage()
    ]
    assert len(refusals) == 1, caplog.text


def test_web_stack_up_follows_a_relocated_agent_data_root_for_control_target(monkeypatch, tmp_path):
    """`agent_data.base_dir` moves the tree, because it moves the bind source.

    A project that relocated its agent-data root has the overlay bind
    `<base_dir>/control_target/<user>`, so provisioning the stock
    `var/agent_data` path there would create a directory nothing mounts and leave
    the real bind source to the container runtime -- root-owned, and reported as
    a successful provisioning.
    """
    _up_with_roster(monkeypatch, tmp_path, roster=("alice",), config=_relocated_config("srv/data"))

    assert _dir_mode(tmp_path / "srv" / "data" / "control_target" / "alice") == 0o2770
    assert not (tmp_path / _CONTROL_TREE_RELPATH).exists()


def test_web_stack_up_expands_a_home_relative_agent_data_root_for_control_target(
    monkeypatch, tmp_path
):
    """A `~` root is expanded, not joined onto the project.

    Every other side of the same bind expands it -- the render's mount source and
    the record writer's own resolver both do -- so a deploy that joined it would
    provision a literal `~` directory beside the project while the container
    mounted the one in the account's home.
    """
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))

    _up_with_roster(
        monkeypatch, tmp_path, roster=("alice",), config=_relocated_config("~/osprey_data")
    )

    assert _dir_mode(home / "osprey_data" / "control_target" / "alice") == 0o2770
    assert not (tmp_path / "~").exists()


@pytest.mark.parametrize(
    "spell_base_dir",
    [
        pytest.param(lambda tmp_path: None, id="stock"),
        pytest.param(lambda tmp_path: "srv/data", id="under-the-project"),
        pytest.param(lambda tmp_path: "~/osprey_data", id="home-relative"),
        pytest.param(lambda tmp_path: str(tmp_path / "elsewhere"), id="absolute"),
    ],
)
def test_provisioned_control_target_dir_is_the_source_the_render_binds(
    monkeypatch, tmp_path, spell_base_dir
):
    """The provisioned directory and the bind source are two spellings of one path.

    They are written independently -- the deploy resolves a host path, the render
    emits a compose source with no filesystem to resolve against -- and nothing
    reports a disagreement: the deploy provisions one directory, the runtime
    creates the other root-owned, and the chip then fails closed on a deployment
    that changed nothing about control.

    Over every shape `agent_data.base_dir` can take, because each is anchored by
    a different rule on each side: the project-relative one is joined onto two
    different roots, the home-relative one is expanded against the account
    running the deploy, and the absolute one is carried through untouched.
    """
    from osprey.deployment.web_terminals import render

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    base_dir = spell_base_dir(tmp_path)
    config = _sidecar_config("local") if base_dir is None else _relocated_config(base_dir)

    _up_with_roster(monkeypatch, tmp_path, roster=("alice",), config=config)

    bound = _host_dir_for_mount_source(
        tmp_path, render._control_context_mount_source(config, "alice")
    )
    assert _dir_mode(bound) == 0o2770


# ---------------------------------------------------------------------------
# Web-only deploys: derived services start with the terminals
# ---------------------------------------------------------------------------


def _stub_services_path(monkeypatch, tmp_path):
    """`_stub_web_stack` plus the services invocation's own collaborators.

    Returns the ordered argv of every compose invocation, services and web alike.
    """
    from contextlib import contextmanager

    from osprey.deployment import container_lifecycle

    _stub_web_stack(monkeypatch, tmp_path)
    recorded: list[list[str]] = []

    def _fake_run_captured(cmd, **kwargs):
        recorded.append(list(cmd))
        return completed()

    @contextmanager
    def _fake_watch(*_a, **_kw):
        yield {}

    monkeypatch.setattr(provision, "run_captured", _fake_run_captured)
    monkeypatch.setattr(provision, "watched_compose_up", _fake_watch)
    monkeypatch.setattr(
        provision,
        "compose_base_cmd",
        lambda runtime, files, *a, **kw: ["compose", *[x for f in files for x in ("-f", f)]],
    )
    monkeypatch.setattr(
        provision,
        "web_stack_compose_cmd",
        lambda *a, **kw: ["compose", "-f", "build/docker-compose.web.yml"],
    )
    monkeypatch.setattr(container_lifecycle, "_resolve_prebuilt_images", lambda config: False)
    monkeypatch.setattr(
        container_lifecycle,
        "_compose_build_selection",
        lambda *a, **kw: container_lifecycle.ComposeBuildSelection(build=(), held={}),
    )
    return recorded


_TOP_LEVEL = "build/services/docker-compose.yml"
_AGENT_RECORD = "build/services/agent_record/docker-compose.yml"
_HISTORY = "build/services/history/docker-compose.yml"


def _ups(recorded):
    return [cmd for cmd in recorded if "up" in cmd]


def test_web_only_provision_brings_up_agent_record_before_the_terminals(monkeypatch, tmp_path):
    """agent-record is rendered for every deployment and is not listed in
    `deployed_services`, so a web-only deploy must still run the services
    `up` for it — and before the terminals, which write into the record."""
    recorded = _stub_services_path(monkeypatch, tmp_path)
    config = _sidecar_config("local")
    config.pop("deployed_services", None)

    provision.deploy_up_web_terminals(config, [_TOP_LEVEL, _AGENT_RECORD], False, {}, [])

    ups = _ups(recorded)
    services_up = [cmd for cmd in ups if _AGENT_RECORD in cmd]
    web_up = [cmd for cmd in ups if "build/docker-compose.web.yml" in cmd]
    assert services_up and web_up, recorded
    assert ups.index(services_up[0]) < ups.index(web_up[0])
    assert services_up[0][-2:] == ["up", "-d"]


def test_web_only_provision_without_a_rendered_service_skips_the_services_stack(
    monkeypatch, tmp_path
):
    """The network-only top-level file names no service; `compose up` on it
    alone fails with `no service selected`, so no services invocation runs."""
    recorded = _stub_services_path(monkeypatch, tmp_path)
    config = _sidecar_config("local")
    config.pop("deployed_services", None)

    provision.deploy_up_web_terminals(config, [_TOP_LEVEL], False, {}, [])

    assert not [cmd for cmd in recorded if _TOP_LEVEL in cmd], recorded
    assert any(cmd[-2:] == ["up", "-d"] for cmd in recorded)


def test_a_compose_file_outside_the_derived_set_does_not_start_the_services_stack(
    monkeypatch, tmp_path
):
    """Only a derived service's own file counts: a leftover service directory the
    config neither lists nor derives brings nothing up."""
    recorded = _stub_services_path(monkeypatch, tmp_path)
    config = _sidecar_config("local")
    config.pop("deployed_services", None)
    stray = "build/services/not_a_derived_service/docker-compose.yml"

    provision.deploy_up_web_terminals(config, [_TOP_LEVEL, stray], False, {}, [])

    assert not [cmd for cmd in recorded if stray in cmd], recorded


def test_a_listed_service_still_starts_with_the_derived_services(monkeypatch, tmp_path):
    """A deployment that lists a service keeps its single services `up`, which
    carries every rendered file — listed and derived — in one invocation."""
    recorded = _stub_services_path(monkeypatch, tmp_path)
    config = _sidecar_config("local")
    config["deployed_services"] = ["archive"]
    archive = "build/services/archive/docker-compose.yml"
    files = [_TOP_LEVEL, archive, _HISTORY, _AGENT_RECORD]

    provision.deploy_up_web_terminals(config, files, False, {}, [])

    services_ups = [cmd for cmd in _ups(recorded) if archive in cmd]
    assert len(services_ups) == 1, recorded
    assert all(f in services_ups[0] for f in files)


def test_the_history_service_counts_only_when_the_config_derives_it():
    """history is derived exactly when the config deploys the history page;
    a history file the config does not derive is not a reason to start the stack."""
    from osprey.deployment.compose_generator import HISTORY_TEMPLATE_DIR, derived_compose_dirs

    config = _sidecar_config("local")
    config.pop("deployed_services", None)
    assert HISTORY_TEMPLATE_DIR not in derived_compose_dirs(config)

    assert provision._services_stack_has_services(config, [_TOP_LEVEL, _AGENT_RECORD])
    assert not provision._services_stack_has_services(config, [_TOP_LEVEL, _HISTORY])
