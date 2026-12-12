"""``.env.dispatch-worker``: the dispatch worker's env is an allow-list, never the chain.

The worker runs an agent headless, so the deployment's env chain — which holds
every secret, the forge tokens among them — is never handed to it. ``osprey
build`` and every start write one file from the chain instead: what a web
terminal on the worker's render is entitled to, every variable the render
references, and the worker's own knobs. These tests pin what goes in, what
never does, when a missing variable refuses, and the paths that write it.
"""

from __future__ import annotations

import json
import logging
import shutil
import stat
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.deployment.dispatch_worker_env import (
    DIGEST_ENV,
    DISPATCH_WORKER_ENV_FILENAME,
    DispatchWorkerEnvError,
    digest_env,
    ensure_dispatch_worker_env,
)
from osprey_connectors.dotenv import parse_dotenv_file

_WORKER_TEMPLATE = "services/dispatch_worker/docker-compose.yml.j2"


# ── a synthetic deployment ───────────────────────────────────────────────────


def _config(*, image_source: str | None = "local", **extra: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "project_name": "demo",
        "system": {"timezone": "UTC"},
        "deployed_services": ["event_dispatcher", "dispatch_worker"],
        "services": {"dispatch_worker": {}},
    }
    if image_source is not None:
        config["modules"] = {"web_terminals": {"enabled": True, "image_source": image_source}}
    config.update(extra)
    return config


def _render_config(**extra: Any) -> dict[str, Any]:
    render: dict[str, Any] = {
        "claude_code": {"provider": "anthropic"},
        "api": {
            "providers": {
                "anthropic": {"api_key": "${ANTHROPIC_API_KEY}"},
                "openai": {"api_key": "${OPENAI_API_KEY}"},
            }
        },
        "control_system": {"writes": "never"},
        "system": {"timezone": "UTC"},
    }
    render.update(extra)
    return render


def _repo(
    tmp_path: Path,
    chain: dict[str, str] | None,
    render: dict[str, Any] | None = None,
    mcp: dict[str, Any] | None = None,
    settings: dict[str, Any] | None = None,
) -> Path:
    repo = tmp_path / "repo"
    build = repo / "build"
    build.mkdir(parents=True)
    if chain is not None:
        (repo / ".env").write_text(
            "".join(f"{key}={value}\n" for key, value in chain.items()), encoding="utf-8"
        )
    (build / "config.yml").write_text(
        yaml.safe_dump(render if render is not None else _render_config()), encoding="utf-8"
    )
    if mcp is not None:
        (build / ".mcp.json").write_text(json.dumps(mcp), encoding="utf-8")
    if settings is not None:
        (build / ".claude").mkdir()
        (build / ".claude" / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    return repo


def _file(repo: Path) -> dict[str, str]:
    return parse_dotenv_file(repo / DISPATCH_WORKER_ENV_FILENAME)


_FORGE_AND_PROXY = {
    "CHANGE_PROPOSALS_TOKEN": "cp-secret",
    "CHANGE_PROPOSALS_FORGE_URL": "https://forge.example",
    "PANEL_BUILDER_TOKEN": "pb-secret",
    "HTTP_PROXY": "http://proxy.example:3128",
    "https_proxy": "http://proxy.example:3128",
    "NO_PROXY": "localhost",
}


# ── what goes in ─────────────────────────────────────────────────────────────


class TestWhatTheFileHolds:
    def test_the_provider_key_and_the_timezone(self, tmp_path: Path):
        repo = _repo(tmp_path, {"ANTHROPIC_API_KEY": "sk-a", "UNRELATED_SECRET": "x"})
        ensure_dispatch_worker_env(_config(), repo)
        held = _file(repo)
        assert held["ANTHROPIC_API_KEY"] == "sk-a"
        assert held["TZ"] == "UTC"
        assert "UNRELATED_SECRET" not in held

    def test_no_forge_token_and_no_proxy_line(self, tmp_path: Path):
        render = _render_config(
            change_proposals={"token": "${CHANGE_PROPOSALS_TOKEN}"},
            web={"proxy": "${HTTP_PROXY}"},
        )
        repo = _repo(tmp_path, {"ANTHROPIC_API_KEY": "sk-a", **_FORGE_AND_PROXY}, render)
        ensure_dispatch_worker_env(_config(), repo)
        text = (repo / DISPATCH_WORKER_ENV_FILENAME).read_text(encoding="utf-8")
        assert "CHANGE_PROPOSALS_" not in text
        assert "PANEL_BUILDER_" not in text
        assert "proxy" not in text.lower().replace("dispatch-worker", "")

    def test_an_excluded_forge_reference_never_fails_the_build(self, tmp_path: Path):
        render = _render_config(change_proposals={"token": "${CHANGE_PROPOSALS_TOKEN}"})
        repo = _repo(tmp_path, {"ANTHROPIC_API_KEY": "sk-a"}, render)
        report = ensure_dispatch_worker_env(_config(image_source="local"), repo)
        assert report.missing == []

    def test_an_archiver_credential_and_a_facility_variable(self, tmp_path: Path):
        render = _render_config(
            archiver={
                "type": "mongodb_archiver",
                "mongodb_archiver": {
                    "host": "localhost",
                    "port": 27017,
                    "auth": {"username": "osprey", "password_env": "MONGO_ROOT_PASSWORD"},
                },
            },
            facility={"gateway": "${SITE_GATEWAY_HOST}"},
        )
        chain = {"MONGO_ROOT_PASSWORD": "m-secret", "SITE_GATEWAY_HOST": "gw.example"}
        repo = _repo(tmp_path, chain, render)
        ensure_dispatch_worker_env(_config(), repo)
        held = _file(repo)
        assert held["MONGO_ROOT_PASSWORD"] == "m-secret"
        assert held["SITE_GATEWAY_HOST"] == "gw.example"

    def test_a_reference_embedded_in_a_string_brings_its_variable(self, tmp_path: Path):
        render = _render_config(
            ariel={"database": {"uri": "postgresql://ariel:${ARIEL_DB_PASSWORD}@db:5432/ariel"}}
        )
        repo = _repo(tmp_path, {"ARIEL_DB_PASSWORD": "pw"}, render)
        ensure_dispatch_worker_env(_config(), repo)
        assert _file(repo)["ARIEL_DB_PASSWORD"] == "pw"

    def test_epics_ca_addr_list_reaches_the_worker_from_the_mcp_servers(self, tmp_path: Path):
        mcp = {
            "mcpServers": {"controls": {"env": {"EPICS_CA_ADDR_LIST": "${EPICS_CA_ADDR_LIST:-}"}}}
        }
        repo = _repo(tmp_path, {"EPICS_CA_ADDR_LIST": "10.0.0.255"}, mcp=mcp)
        ensure_dispatch_worker_env(_config(), repo)
        assert _file(repo)["EPICS_CA_ADDR_LIST"] == "10.0.0.255"

    def test_a_settings_env_block_reference(self, tmp_path: Path):
        settings = {"env": {"EPICS_PVA_ADDR_LIST": "${EPICS_PVA_ADDR_LIST}"}}
        repo = _repo(tmp_path, {"EPICS_PVA_ADDR_LIST": "10.0.0.1"}, settings=settings)
        ensure_dispatch_worker_env(_config(), repo)
        assert _file(repo)["EPICS_PVA_ADDR_LIST"] == "10.0.0.1"

    def test_the_workers_own_variables(self, tmp_path: Path):
        chain = {"DISPATCH_WORKER_TOKEN": "t", "DISPATCH_EXTRA": "1", "RETENTION_DAYS": "30"}
        repo = _repo(tmp_path, chain)
        ensure_dispatch_worker_env(_config(), repo)
        held = _file(repo)
        assert {key: held.get(key) for key in chain} == chain

    def test_olog_disabled_with_its_password_unset_still_builds(self, tmp_path: Path):
        render = _render_config(
            modules={"olog": {"enabled": False, "password_env_var": "OLOG_PASSWORD"}}
        )
        repo = _repo(tmp_path, {"ANTHROPIC_API_KEY": "sk-a"}, render)
        report = ensure_dispatch_worker_env(_config(image_source="local"), repo)
        assert report.missing == []
        assert "OLOG_PASSWORD" not in _file(repo)

    def test_olog_disabled_never_copies_its_password(self, tmp_path: Path):
        render = _render_config(
            modules={"olog": {"enabled": False, "password_env_var": "OLOG_PASSWORD"}}
        )
        repo = _repo(tmp_path, {"OLOG_PASSWORD": "o-secret"}, render)
        ensure_dispatch_worker_env(_config(), repo)
        assert "OLOG_PASSWORD" not in _file(repo)

    def test_a_launch_token_reference_does_not_grant_the_token(self, tmp_path: Path):
        """A read-only render's servers name the token; only the predicate grants it."""
        mcp = {
            "mcpServers": {
                "bluesky": {"env": {"BLUESKY_LAUNCH_TOKEN": "${BLUESKY_LAUNCH_TOKEN:-}"}}
            }
        }
        repo = _repo(tmp_path, {"BLUESKY_LAUNCH_TOKEN": "arm"}, mcp=mcp)
        ensure_dispatch_worker_env(_config(), repo)
        assert "BLUESKY_LAUNCH_TOKEN" not in _file(repo)

    def test_a_reference_does_not_grant_a_predicate_governed_credential(self, tmp_path: Path):
        """A read-only render naming the dispatcher token is still denied it."""
        mcp = {
            "mcpServers": {
                "events": {"env": {"EVENT_DISPATCHER_TOKEN": "${EVENT_DISPATCHER_TOKEN:-}"}}
            }
        }
        repo = _repo(tmp_path, {"EVENT_DISPATCHER_TOKEN": "tok"}, mcp=mcp)
        ensure_dispatch_worker_env(_config(), repo)
        assert "EVENT_DISPATCHER_TOKEN" not in _file(repo)

    def test_the_file_is_mode_0600(self, tmp_path: Path):
        repo = _repo(tmp_path, {"ANTHROPIC_API_KEY": "sk-a"})
        ensure_dispatch_worker_env(_config(), repo)
        mode = stat.S_IMODE((repo / DISPATCH_WORKER_ENV_FILENAME).stat().st_mode)
        assert mode == 0o600


# ── when a missing variable refuses ──────────────────────────────────────────


class TestMissingReferences:
    def _render(self) -> dict[str, Any]:
        return _render_config(facility={"gateway": "${SITE_GATEWAY_HOST}"})

    def test_local_image_source_fails_naming_the_variable(self, tmp_path: Path):
        repo = _repo(tmp_path, {"ANTHROPIC_API_KEY": "sk-a"}, self._render())
        with pytest.raises(DispatchWorkerEnvError, match="SITE_GATEWAY_HOST"):
            ensure_dispatch_worker_env(_config(image_source="local"), repo)
        assert not (repo / DISPATCH_WORKER_ENV_FILENAME).exists()

    @pytest.mark.parametrize("image_source", ["registry", None])
    def test_registry_mode_only_warns_naming_it(
        self, tmp_path: Path, image_source: str | None, caplog: pytest.LogCaptureFixture
    ):
        repo = _repo(tmp_path, {"ANTHROPIC_API_KEY": "sk-a"}, self._render())
        with caplog.at_level(logging.WARNING):
            report = ensure_dispatch_worker_env(_config(image_source=image_source), repo)
        assert report.missing == ["SITE_GATEWAY_HOST"]
        assert "SITE_GATEWAY_HOST" in caplog.text
        assert "SITE_GATEWAY_HOST" not in _file(repo)
        assert _file(repo)["ANTHROPIC_API_KEY"] == "sk-a"

    def test_a_reference_with_a_default_never_fails(self, tmp_path: Path):
        render = _render_config(facility={"gateway": "${SITE_GATEWAY_HOST:-gw.default}"})
        repo = _repo(tmp_path, {}, render)
        report = ensure_dispatch_worker_env(_config(image_source="local"), repo)
        assert report.missing == []

    def test_an_unused_providers_key_never_fails_and_is_never_copied(self, tmp_path: Path):
        """The provider catalog lists every provider; only the one in use is granted."""
        repo = _repo(tmp_path, {"ANTHROPIC_API_KEY": "sk-a", "OPENAI_API_KEY": "sk-o"})
        report = ensure_dispatch_worker_env(_config(image_source="local"), repo)
        assert report.missing == []
        assert _file(repo)["ANTHROPIC_API_KEY"] == "sk-a"
        assert "OPENAI_API_KEY" not in _file(repo)


# ── when it is written ───────────────────────────────────────────────────────


class TestWhenItIsWritten:
    def test_nothing_without_a_dispatch_worker(self, tmp_path: Path):
        repo = _repo(tmp_path, {"ANTHROPIC_API_KEY": "sk-a"})
        config = _config()
        config["deployed_services"] = ["event_dispatcher"]
        ensure_dispatch_worker_env(config, repo, require_file=True)
        assert not (repo / DISPATCH_WORKER_ENV_FILENAME).exists()
        assert digest_env(repo, config) == {}

    def test_a_chainless_artifact_build_writes_nothing(self, tmp_path: Path):
        repo = _repo(tmp_path, None)
        report = ensure_dispatch_worker_env(_config(image_source="local"), repo)
        assert report.written is False
        assert not (repo / DISPATCH_WORKER_ENV_FILENAME).exists()

    def test_a_start_with_no_chain_and_no_file_names_osprey_build(self, tmp_path: Path):
        from osprey.deployment.container_lifecycle import _ensure_dispatch_worker_env

        repo = _repo(tmp_path, None)
        with pytest.raises(DispatchWorkerEnvError, match="osprey build"):
            _ensure_dispatch_worker_env(_config(), repo)

    def test_a_start_with_no_chain_keeps_the_file_a_build_wrote(self, tmp_path: Path):
        from osprey.deployment.container_lifecycle import _ensure_dispatch_worker_env

        repo = _repo(tmp_path, {"ANTHROPIC_API_KEY": "sk-a"})
        ensure_dispatch_worker_env(_config(), repo)
        (repo / ".env").unlink()
        _ensure_dispatch_worker_env(_config(), repo)
        assert _file(repo)["ANTHROPIC_API_KEY"] == "sk-a"

    def test_a_start_regenerates_on_drift_and_moves_the_digest(self, tmp_path: Path):
        from osprey.deployment.container_lifecycle import _ensure_dispatch_worker_env

        repo = _repo(tmp_path, {"ANTHROPIC_API_KEY": "sk-old"})
        _ensure_dispatch_worker_env(_config(), repo)
        before = digest_env(repo, _config())[DIGEST_ENV]
        (repo / ".env").write_text("ANTHROPIC_API_KEY=sk-new\n", encoding="utf-8")
        _ensure_dispatch_worker_env(_config(), repo)
        assert _file(repo)["ANTHROPIC_API_KEY"] == "sk-new"
        assert digest_env(repo, _config())[DIGEST_ENV] != before

    def test_an_unchanged_chain_leaves_the_file_alone(self, tmp_path: Path):
        repo = _repo(tmp_path, {"ANTHROPIC_API_KEY": "sk-a"})
        assert ensure_dispatch_worker_env(_config(), repo).written is True
        assert ensure_dispatch_worker_env(_config(), repo).written is False

    def test_runtime_env_carries_the_digest(self, tmp_path: Path):
        from osprey.agent_record.credentials import files_digest
        from osprey.deployment.runtime_helper import runtime_env

        repo = _repo(tmp_path, {"ANTHROPIC_API_KEY": "sk-a"})
        config = _config(project_root=str(repo))
        ensure_dispatch_worker_env(config, repo)
        env = runtime_env(config, {})
        assert env[DIGEST_ENV] == files_digest(repo, [DISPATCH_WORKER_ENV_FILENAME])

    def test_a_deployment_without_web_terminals_renders_and_starts_with_the_file(
        self, tmp_path: Path
    ):
        from osprey.deployment.container_lifecycle import _ensure_dispatch_worker_env

        config = _config(image_source=None, project_root=str(tmp_path / "repo"))
        services = _worker_services(_render_worker(config))
        assert ".env.dispatch-worker" in _env_files(services["dispatch-worker-1"])
        repo = _repo(tmp_path, {"ANTHROPIC_API_KEY": "sk-a"})
        _ensure_dispatch_worker_env(config, repo)
        assert _file(repo)["ANTHROPIC_API_KEY"] == "sk-a"


# ── the rendered worker compose ──────────────────────────────────────────────


def _render_worker(config: dict[str, Any]) -> str:
    from importlib import resources

    from jinja2 import Environment, FileSystemLoader

    from osprey.deployment.compose_generator import _inject_project_metadata

    context = _inject_project_metadata(config)
    context["osprey_env_chain"] = [".env.shared", ".env"]
    environment = Environment(
        loader=FileSystemLoader(str(resources.files("osprey").joinpath("templates"))),
        autoescape=False,
        keep_trailing_newline=True,
    )
    return environment.get_template(_WORKER_TEMPLATE).render(**context)


def _worker_services(rendered: str) -> dict[str, dict[str, Any]]:
    services = yaml.safe_load(rendered)["services"]
    return {key: value for key, value in services.items() if key.startswith("dispatch-worker")}


def _env_files(service: dict[str, Any]) -> list[str]:
    files = service.get("env_file") or []
    return [files] if isinstance(files, str) else [str(item) for item in files]


class TestTheRenderedWorker:
    def test_the_env_chain_is_never_an_env_file(self):
        from osprey_connectors.dotenv import ENV_CHAIN_FILENAMES

        services = _worker_services(_render_worker(_config(project_root="/r/demo")))
        for service in services.values():
            files = _env_files(service)
            assert files[0] == ".env.dispatch-worker"
            assert not {Path(f).name for f in files} & set(ENV_CHAIN_FILENAMES)

    def test_the_digest_label(self):
        services = _worker_services(_render_worker(_config(project_root="/r/demo")))
        labels = services["dispatch-worker-1"]["labels"]
        assert labels["osprey.dispatch-worker.env.digest"] == f"${{{DIGEST_ENV}:-}}"

    def test_the_proxy_override_reaches_the_worker_and_the_file_holds_no_proxy(
        self, tmp_path: Path
    ):
        from osprey.deployment.proxy_env import compose_proxy_override

        repo = _repo(tmp_path, {"ANTHROPIC_API_KEY": "sk-a", **_FORGE_AND_PROXY})
        compose = repo / "build" / "services" / "dispatch_worker" / "docker-compose.yml"
        compose.parent.mkdir(parents=True)
        compose.write_text(_render_worker(_config(project_root=str(repo))), encoding="utf-8")
        override = compose_proxy_override(
            repo,
            [compose],
            environ={"HTTP_PROXY": "http://proxy.example:3128"},
            network_names=["dispatch-worker-1", "event-dispatcher"],
        )
        assert override is not None
        environment = override["services"]["dispatch-worker-1"]["environment"]
        assert {"HTTP_PROXY", "http_proxy", "NO_PROXY", "no_proxy"} <= set(environment)
        assert "dispatch-worker-1" in environment["NO_PROXY"]
        assert "event-dispatcher" in environment["NO_PROXY"]
        ensure_dispatch_worker_env(_config(), repo)
        held = {key.upper() for key in _file(repo)}
        assert not held & {"HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY"}


# ── over real builds ─────────────────────────────────────────────────────────

_CHAIN = (
    "ANTHROPIC_API_KEY=sk-demo-1\n"
    "MONGO_ROOT_PASSWORD=mongo-demo\n"
    "EPICS_CA_ADDR_LIST=10.0.0.255\n"
    "CHANGE_PROPOSALS_TOKEN=cp-demo\n"
    "PANEL_BUILDER_TOKEN=pb-demo\n"
    "HTTP_PROXY=http://proxy.example:3128\n"
)


@pytest.fixture(scope="module")
def built_demo(tmp_path_factory: pytest.TempPathFactory):
    from tests._builds import init_project, run_build

    repo = init_project(tmp_path_factory.mktemp("dispatch-env"), "demo", "demo")
    with (repo / ".env").open("a", encoding="utf-8") as fh:
        fh.write(_CHAIN)
    result = run_build(repo)
    assert result.exit_code == 0, result.output
    yield repo
    shutil.rmtree(repo, ignore_errors=True)


class TestOverARealBuild:
    def test_the_build_writes_the_file_at_mode_0600(self, built_demo: Path):
        path = built_demo / DISPATCH_WORKER_ENV_FILENAME
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        held = _file(built_demo)
        assert held["ANTHROPIC_API_KEY"] == "sk-demo-1"
        assert held["EPICS_CA_ADDR_LIST"] == "10.0.0.255"
        text = path.read_text(encoding="utf-8")
        assert "CHANGE_PROPOSALS_" not in text and "PANEL_BUILDER_" not in text
        assert "HTTP_PROXY" not in text

    def test_every_worker_reads_the_file_and_not_the_chain(self, built_demo: Path):
        from osprey_connectors.dotenv import ENV_CHAIN_FILENAMES

        compose = built_demo / "build" / "services" / "dispatch_worker" / "docker-compose.yml"
        services = _worker_services(compose.read_text(encoding="utf-8"))
        assert services
        for service in services.values():
            files = _env_files(service)
            assert ".env.dispatch-worker" in files
            assert not {Path(f).name for f in files} & set(ENV_CHAIN_FILENAMES)

    def test_a_rotated_chain_value_reaches_the_regenerated_file(self, built_demo: Path):
        from tests._builds import run_build

        env = built_demo / ".env"
        original = env.read_text(encoding="utf-8")
        env.write_text(original.replace("sk-demo-1", "sk-demo-2"), encoding="utf-8")
        try:
            result = run_build(built_demo)
            assert result.exit_code == 0, result.output
            assert _file(built_demo)["ANTHROPIC_API_KEY"] == "sk-demo-2"
        finally:
            # The fixture is shared by the module: put the chain and the file it
            # generates back, so no other test depends on running before this one.
            env.write_text(original, encoding="utf-8")
            restored = run_build(built_demo)
            assert restored.exit_code == 0, restored.output
        assert _file(built_demo)["ANTHROPIC_API_KEY"] == "sk-demo-1"


def test_a_registry_mode_deploy_host_sequence_passes_ups_check(
    tmp_path_factory: pytest.TempPathFactory,
):
    """build, ``osprey users env``, then the start path's check, on a registry deployment."""
    from click.testing import CliRunner

    from osprey.cli.main import cli
    from osprey.deployment.container_lifecycle import _ensure_dispatch_worker_env
    from tests._builds import init_project, run_build

    repo = init_project(tmp_path_factory.mktemp("dispatch-env-registry"), "demo", "demo")
    try:
        profile = repo / "profile.yml"
        text = profile.read_text(encoding="utf-8")
        assert "    image_source: local\n" in text
        profile.write_text(
            text.replace("    image_source: local\n", "    image_source: registry\n").replace(
                "  modules.web_terminals:\n",
                "  registry.url: registry.example/osprey\n  modules.web_terminals:\n",
                1,
            ),
            encoding="utf-8",
        )
        with (repo / ".env").open("a", encoding="utf-8") as fh:
            fh.write("ANTHROPIC_API_KEY=sk-registry\n")
        result = run_build(repo)
        assert result.exit_code == 0, result.output
        users = CliRunner().invoke(
            cli, ["users", "env", "--repo", str(repo), "--output", str(repo / ".env.users")]
        )
        assert users.exit_code == 0, users.output
        config = yaml.safe_load((repo / "build" / "config.yml").read_text(encoding="utf-8"))
        assert config["modules"]["web_terminals"]["image_source"] == "registry"
        _ensure_dispatch_worker_env(config, repo)
        assert _file(repo)["ANTHROPIC_API_KEY"] == "sk-registry"
    finally:
        shutil.rmtree(repo, ignore_errors=True)
