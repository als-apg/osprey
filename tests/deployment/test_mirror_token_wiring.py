"""The tracker mirror's wiring: the token, the CA bundles and the proxy reach agent-record alone.

What is load-bearing:

**The token travels in one file only agent-record lists.** With
``requests.mirror.tracker`` set, ``osprey up`` copies the value of the variable
``requests.mirror.token_env`` names, from the environment of the person
starting the stack, into ``.env.agent-record.mirror-token`` (mode 0600). Only
agent-record's ``env_file`` names it, its recreate digest covers it, and the
ingest secret set scrubs it. No other service, dispatch workers and terminals
included, is handed the file or the variable.

**A shared environment file may not hold it.** Dispatch workers and terminals
receive the env chain and ``.env.users``; start refuses, naming the file, while
one of them sets the variable, and nothing is copied.

**The first outbound call gets the deployment's network.** The env chain's CA
bundle variables reach agent-record with the file mounted read-only at the same
path; the proxy variables reach it through the invocation's proxy override.

**Nothing is rendered when the tracker is unset.**

The host-local record process gets the token from the same file.
"""

from __future__ import annotations

import copy
import os
import stat
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.agent_record import credentials as creds
from osprey.agent_record import host
from osprey.agent_runner.project_paths import CLAUDE_CONFIG_DIR_ENV
from osprey.deployment.compose_generator import (
    _inject_project_metadata,
    _resolve_agent_record_render_context,
)
from osprey.deployment.proxy_env import compose_proxy_override
from osprey.deployment.web_terminals.render import render_web_terminals
from tests.deployment.test_compose_generator import _packaged_compose_template
from tests.deployment.web_terminals.test_golden_render import EXAMPLE_CONFIG

TEMPLATE = "services/agent_record/docker-compose.yml.j2"
DISPATCH_TEMPLATE = "services/dispatch_worker/docker-compose.yml.j2"
SERVICE_KEY = "agent-record"
TOKEN_ENV = "OSPREY_TEST_MIRROR_TOKEN"
TOKEN = "mirror-token-0123456789"
TRACKER = {"tracker": "als-apg/requests", "token_env": TOKEN_ENV}


def _config(tmp_path: Path, *, tracker: bool = True, **extra: Any) -> dict[str, Any]:
    web = copy.deepcopy(EXAMPLE_CONFIG["modules"]["web_terminals"])
    web["users"] = ["alice", "bob"]
    config: dict[str, Any] = {
        "project_name": "dls",
        "project_root": str(tmp_path),
        "system": {"timezone": "UTC"},
        "deployment": {},
        "control_system": {},
        "services": {"dispatch_worker": {"worker_count": 2}},
        "deployed_services": ["dispatch_worker"],
        "modules": {"web_terminals": web},
        "registry": copy.deepcopy(EXAMPLE_CONFIG["registry"]),
        "deploy": copy.deepcopy(EXAMPLE_CONFIG["deploy"]),
    }
    if tracker:
        config["requests"] = {"mirror": dict(TRACKER)}
    config.update(extra)
    return config


def _render(config: dict[str, Any], template: str = TEMPLATE) -> str:
    context = _inject_project_metadata(copy.deepcopy(config))
    return _packaged_compose_template(template).render(**context)


def _record(config: dict[str, Any]) -> dict[str, Any]:
    return yaml.safe_load(_render(config))["services"][SERVICE_KEY]


def _start(tmp_path: Path, config: dict[str, Any], environ: dict[str, str] | None = None):
    environ = {TOKEN_ENV: TOKEN} if environ is None else environ
    return creds.ensure_agent_record_credentials(
        tmp_path, config, reader_keys=True, mirror_environ=environ
    )


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(CLAUDE_CONFIG_DIR_ENV, str(tmp_path / "claude-home"))
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)


# ── The token ────────────────────────────────────────────────────────────────


def test_start_copies_the_token_into_an_owner_only_file(tmp_path: Path) -> None:
    config = _config(tmp_path)
    _start(tmp_path, config)

    path = tmp_path / creds.MIRROR_TOKEN_FILE
    assert path.read_text(encoding="utf-8") == f"{TOKEN_ENV}={TOKEN}\n"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert creds.credential_file_problems(tmp_path, config) == []


def test_the_record_service_lists_the_token_file(tmp_path: Path) -> None:
    config = _config(tmp_path)

    assert creds.MIRROR_TOKEN_FILE in creds.owner_files(config)[creds.RECORD_SERVICE]
    assert _record(config)["env_file"] == [creds.SERVICE_FILE, creds.MIRROR_TOKEN_FILE]


def test_the_recreate_digest_covers_the_token(tmp_path: Path) -> None:
    config = _config(tmp_path)
    name = creds.digest_env_name(creds.RECORD_SERVICE)

    _start(tmp_path, config)
    before = creds.digest_env(tmp_path, config)[name]
    _start(tmp_path, config, {TOKEN_ENV: TOKEN + "-rotated"})

    assert creds.digest_env(tmp_path, config)[name] != before


def test_ingest_scrubs_the_token(tmp_path: Path) -> None:
    _start(tmp_path, _config(tmp_path))

    value = creds.read_env_value(tmp_path / creds.SERVICE_FILE, creds.SECRETS_ENV)
    assert value is not None
    assert TOKEN in creds.decode_secret_set(value)


def test_no_other_service_lists_the_token_file(tmp_path: Path) -> None:
    config = _config(tmp_path)
    owners = creds.owner_files(config)

    holders = [service for service, files in owners.items() if creds.MIRROR_TOKEN_FILE in files]
    assert holders == [creds.RECORD_SERVICE]
    assert any(service.startswith("dispatch") for service in owners), owners


def test_dispatch_workers_and_terminals_cannot_receive_the_token(tmp_path: Path) -> None:
    config = _config(tmp_path)
    _start(tmp_path, config)

    dispatch = _render(config, DISPATCH_TEMPLATE)
    terminals = "\n".join(render_web_terminals(copy.deepcopy(config)).values())
    for text in (dispatch, terminals):
        assert creds.MIRROR_TOKEN_FILE not in text
        assert TOKEN_ENV not in text
        assert TOKEN not in text
    record = _render(config)
    assert TOKEN_ENV not in record
    assert TOKEN not in record


def test_a_build_copies_no_token(tmp_path: Path) -> None:
    config = _config(tmp_path)
    creds.ensure_agent_record_credentials(tmp_path, config, reader_keys=False)

    path = tmp_path / creds.MIRROR_TOKEN_FILE
    # The env_file agent-record lists exists, and holds nothing.
    assert path.read_text(encoding="utf-8") == ""


def test_a_start_without_the_variable_says_so_and_keeps_an_earlier_token(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)

    first = _start(tmp_path, config, {})
    assert first.mirror_token_missing == TOKEN_ENV
    assert (tmp_path / creds.MIRROR_TOKEN_FILE).read_text(encoding="utf-8") == ""

    _start(tmp_path, config)
    again = _start(tmp_path, config, {})
    assert again.mirror_token_missing is None
    assert creds.mirror_token(tmp_path, config) == TOKEN


@pytest.mark.parametrize("shared", [".env", ".env.shared", ".env.users"])
def test_start_refuses_the_token_in_a_shared_environment_file(tmp_path: Path, shared: str) -> None:
    config = _config(tmp_path)
    (tmp_path / shared).write_text(f"{TOKEN_ENV}={TOKEN}\n", encoding="utf-8")

    _start(tmp_path, config)

    assert creds.mirror_token(tmp_path, config) is None
    problems = creds.credential_file_problems(tmp_path, config)
    assert len(problems) == 1
    problem, remedy = problems[0]
    assert shared in problem
    assert TOKEN_ENV in problem
    assert shared in remedy
    assert TOKEN not in problem + remedy


# ── CA bundles and proxy ─────────────────────────────────────────────────────


def test_the_chains_ca_bundles_reach_the_record_service_mounted(tmp_path: Path) -> None:
    bundle = tmp_path / "site-ca.pem"
    bundle.write_text("-----BEGIN CERTIFICATE-----\n", encoding="utf-8")
    (tmp_path / ".env.shared").write_text(
        f"SSL_CERT_FILE={bundle}\nREQUESTS_CA_BUNDLE={tmp_path / 'absent.pem'}\n",
        encoding="utf-8",
    )
    service = _record(_config(tmp_path))

    assert service["environment"]["SSL_CERT_FILE"] == str(bundle)
    # A path naming no file is left out: the image's own bundle answers.
    assert "REQUESTS_CA_BUNDLE" not in service["environment"]
    binds = [m for m in service["volumes"] if isinstance(m, dict)]
    assert binds == [
        {"type": "bind", "source": str(bundle), "target": str(bundle), "read_only": True}
    ]


def test_the_proxy_reaches_the_record_service(tmp_path: Path) -> None:
    (tmp_path / ".env.shared").write_text(
        "HTTPS_PROXY=http://proxy.example:8080\n", encoding="utf-8"
    )
    compose = tmp_path / "agent-record.yml"
    compose.write_text(_render(_config(tmp_path)), encoding="utf-8")

    override = compose_proxy_override(tmp_path, [compose], environ={})

    assert override is not None
    environment = override["services"][SERVICE_KEY]["environment"]
    assert environment["HTTPS_PROXY"] == "${HTTPS_PROXY:-}"
    assert environment["https_proxy"] == "${HTTPS_PROXY:-}"


def test_the_tracker_reaches_the_record_service_context(tmp_path: Path) -> None:
    mirror = _resolve_agent_record_render_context(_config(tmp_path))["mirror"]

    assert mirror["tracker"] == "als-apg/requests"


# ── Tracker unset ────────────────────────────────────────────────────────────


def test_nothing_is_rendered_when_the_tracker_is_unset(tmp_path: Path) -> None:
    bundle = tmp_path / "site-ca.pem"
    bundle.write_text("-----BEGIN CERTIFICATE-----\n", encoding="utf-8")
    (tmp_path / ".env.shared").write_text(f"SSL_CERT_FILE={bundle}\n", encoding="utf-8")
    config = _config(tmp_path, tracker=False)

    assert _resolve_agent_record_render_context(config)["mirror"] is None
    service = _record(config)
    assert service["env_file"] == [creds.SERVICE_FILE]
    assert "SSL_CERT_FILE" not in service["environment"]
    assert all(isinstance(m, str) for m in service["volumes"])
    assert creds.MIRROR_TOKEN_FILE not in {
        name for files in creds.owner_files(config).values() for name in files
    }


def test_no_token_file_is_written_and_a_stale_one_removed_when_the_tracker_is_unset(
    tmp_path: Path,
) -> None:
    _start(tmp_path, _config(tmp_path))
    config = _config(tmp_path, tracker=False)

    report = _start(tmp_path, config)

    assert not (tmp_path / creds.MIRROR_TOKEN_FILE).exists()
    assert creds.MIRROR_TOKEN_FILE in report.purged
    assert report.mirror_token_missing is None
    (tmp_path / ".env").write_text(f"{TOKEN_ENV}={TOKEN}\n", encoding="utf-8")
    assert creds.credential_file_problems(tmp_path, config) == []


# ── The host-local record process ───────────────────────────────────────────


def _child_env(tmp_path: Path, config: dict[str, Any]) -> dict[str, str]:
    state = tmp_path / "state"
    state.mkdir(exist_ok=True)
    return host._child_env(tmp_path, config, state, tmp_path / "config.yml")


def test_the_host_local_record_gets_the_token_from_its_file(tmp_path: Path) -> None:
    config = _config(tmp_path)
    _start(tmp_path, config)

    assert TOKEN_ENV not in os.environ
    assert _child_env(tmp_path, config)[TOKEN_ENV] == TOKEN


def test_the_host_local_record_gets_no_token_when_the_tracker_is_unset(
    tmp_path: Path,
) -> None:
    _start(tmp_path, _config(tmp_path))
    config = _config(tmp_path, tracker=False)
    creds.ensure_agent_record_credentials(tmp_path, config, reader_keys=False)

    assert TOKEN_ENV not in _child_env(tmp_path, config)
