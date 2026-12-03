"""The site proxy the env chain declares reaches every container OSPREY starts.

A deployment says ``HTTP_PROXY`` / ``HTTPS_PROXY`` / ``NO_PROXY`` once, in its
env chain. Every compose invocation then carries an override that sets them in
the ``environment:`` of every service its files define, under both spellings,
so a service that does not read the chain (a bridge, the Bluesky panel, the
agent record, a facility's own fragment) needs no ``env:`` list of its own.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from osprey.deployment.compose_generator import (
    COMPOSE_ENV_FILENAME,
    ENV_SHARED_FILENAME,
    compose_base_cmd,
)
from osprey.deployment.compose_merge import MERGED_COMPOSE_FILENAME, merge_compose_documents
from osprey.deployment.proxy_env import (
    PROXY_ENV_NAMES,
    compose_proxy_override,
    proxy_env_names_with_a_value,
    proxy_environment,
)
from osprey.deployment.runtime_helper import ComposeProvider

PROXY = "http://proxy.example.com:3128"

#: What one container is handed when the chain gives all three names a value.
ALL_SIX = {
    "HTTP_PROXY": "${HTTP_PROXY:-}",
    "http_proxy": "${HTTP_PROXY:-}",
    "HTTPS_PROXY": "${HTTPS_PROXY:-}",
    "https_proxy": "${HTTPS_PROXY:-}",
    "NO_PROXY": "${NO_PROXY:-}",
    "no_proxy": "${NO_PROXY:-}",
}

#: Every shipped service template, rendered at its defaults.
RENDER_DEFAULTS = Path(__file__).parents[1] / "templates" / "render_defaults"

#: A service whose template hands it nothing from the chain, in mapping form.
BRIDGE = """\
services:
  chat-bridge:
    image: bridge:local
    environment:
      BRIDGE_PORT: "8080"
"""

#: Two services in one file, one with a list-form ``environment:``, one with none.
PANEL = """\
services:
  panel:
    image: panel:local
    environment:
      - PANEL_MODE=read
      - TZ
  panel-redis:
    image: redis:7
"""


@pytest.fixture(autouse=True)
def no_proxy_exports(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """The chain each test writes is the only source of a proxy setting."""
    for name in PROXY_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    return monkeypatch


def _repo(tmp_path: Path, shared: str | None = None, local: str | None = None) -> list[str]:
    """A deployment repo with two rendered compose files and the given chain."""
    services = tmp_path / "build" / "services"
    files = []
    for name, text in (("chat_bridge", BRIDGE), ("panel", PANEL)):
        target = services / name / "docker-compose.yml"
        target.parent.mkdir(parents=True)
        target.write_text(text, encoding="utf-8")
        files.append(str(target))
    if shared is not None:
        (tmp_path / ENV_SHARED_FILENAME).write_text(shared, encoding="utf-8")
    if local is not None:
        (tmp_path / COMPOSE_ENV_FILENAME).write_text(local, encoding="utf-8")
    return files


def _chain(*names: str) -> str:
    values = {"HTTP_PROXY": PROXY, "HTTPS_PROXY": PROXY, "NO_PROXY": "localhost,127.0.0.1"}
    return "".join(f"{name}={values[name]}\n" for name in names)


def _f_entries(argv: list[str]) -> list[str]:
    return [argv[i + 1] for i, flag in enumerate(argv) if flag == "-f"]


# ---------------------------------------------------------------------------
# What one container is handed
# ---------------------------------------------------------------------------


def test_each_setting_is_written_under_both_spellings_from_the_uppercase_name() -> None:
    assert proxy_environment(PROXY_ENV_NAMES) == ALL_SIX
    assert list(proxy_environment(PROXY_ENV_NAMES)) == list(ALL_SIX)


def test_a_setting_with_no_value_is_written_under_neither_spelling() -> None:
    assert proxy_environment(["NO_PROXY"]) == {
        "NO_PROXY": "${NO_PROXY:-}",
        "no_proxy": "${NO_PROXY:-}",
    }
    assert proxy_environment([]) == {}


def test_names_are_read_from_the_process_environment_before_the_chain(tmp_path: Path) -> None:
    (tmp_path / ENV_SHARED_FILENAME).write_text(_chain("HTTP_PROXY", "HTTPS_PROXY"))

    environ = {"HTTP_PROXY": " ", "NO_PROXY": "localhost"}

    assert proxy_env_names_with_a_value(tmp_path, environ) == ("HTTPS_PROXY", "NO_PROXY")


# ---------------------------------------------------------------------------
# The override names every service
# ---------------------------------------------------------------------------


def test_a_deployment_that_declares_no_proxy_gets_no_override(tmp_path: Path) -> None:
    files = _repo(tmp_path, shared="FACILITY_HOST=archiver.example.org\n")

    assert compose_proxy_override(tmp_path, files) is None
    assert _f_entries(compose_base_cmd(["docker", "compose"], files, tmp_path)) == files


def test_every_service_of_every_file_is_handed_the_proxy(tmp_path: Path) -> None:
    files = _repo(tmp_path, shared=_chain(*PROXY_ENV_NAMES))

    override = compose_proxy_override(tmp_path, files)

    assert override == {
        "services": {
            "chat-bridge": {"environment": ALL_SIX},
            "panel": {"environment": ALL_SIX},
            "panel-redis": {"environment": ALL_SIX},
        }
    }


def test_only_the_settings_with_a_value_are_handed_on(tmp_path: Path) -> None:
    files = _repo(tmp_path, shared=_chain(*PROXY_ENV_NAMES), local="HTTP_PROXY=\n")

    override = compose_proxy_override(tmp_path, files)

    assert override is not None
    assert list(override["services"]["panel"]["environment"]) == [
        "HTTPS_PROXY",
        "https_proxy",
        "NO_PROXY",
        "no_proxy",
    ]


def test_a_lowercase_chain_name_is_not_a_second_source(tmp_path: Path) -> None:
    files = _repo(tmp_path, shared=f"https_proxy={PROXY}\n")

    assert compose_proxy_override(tmp_path, files) is None


def test_no_proxy_value_is_written_to_the_override(tmp_path: Path) -> None:
    files = _repo(tmp_path, shared=_chain(*PROXY_ENV_NAMES))

    argv = compose_base_cmd(["docker", "compose"], files, tmp_path)

    written = Path(_f_entries(argv)[-1]).read_text(encoding="utf-8")
    assert "proxy.example.com" not in written
    assert "${HTTPS_PROXY:-}" in written


@pytest.mark.parametrize("golden", sorted(RENDER_DEFAULTS.glob("*.yml")), ids=lambda p: p.stem)
def test_every_shipped_service_template_is_covered(golden: Path, tmp_path: Path) -> None:
    """No shipped template needs an ``env:`` list to reach the site proxy."""
    (tmp_path / ENV_SHARED_FILENAME).write_text(_chain(*PROXY_ENV_NAMES), encoding="utf-8")
    defined = yaml.safe_load(golden.read_text(encoding="utf-8")).get("services") or {}

    override = compose_proxy_override(tmp_path, [golden])

    covered = override["services"] if override else {}
    assert list(covered) == list(defined)
    for entry in covered.values():
        assert entry == {"environment": ALL_SIX}


# ---------------------------------------------------------------------------
# Every invocation carries it
# ---------------------------------------------------------------------------


def test_the_docker_argv_passes_the_override_after_the_rendered_files(tmp_path: Path) -> None:
    files = _repo(tmp_path, shared=_chain(*PROXY_ENV_NAMES))

    argv = compose_base_cmd(["docker", "compose"], files, tmp_path)

    entries = _f_entries(argv)
    assert entries[:-1] == files
    override = Path(entries[-1])
    assert override.parent == tmp_path / "build"
    assert override.name.startswith("osprey-proxy.") and override.name.endswith(".override.yml")
    document = yaml.safe_load(override.read_text(encoding="utf-8"))
    assert list(document["services"]) == ["chat-bridge", "panel", "panel-redis"]


def test_a_subset_invocation_names_only_its_own_services(tmp_path: Path) -> None:
    files = _repo(tmp_path, shared=_chain(*PROXY_ENV_NAMES))

    argv = compose_base_cmd(["docker", "compose"], files[:1], tmp_path)

    document = yaml.safe_load(Path(_f_entries(argv)[-1]).read_text(encoding="utf-8"))
    assert list(document["services"]) == ["chat-bridge"]


def test_the_same_invocation_writes_the_same_file(tmp_path: Path) -> None:
    files = _repo(tmp_path, shared=_chain(*PROXY_ENV_NAMES))

    first = compose_base_cmd(["docker", "compose"], files, tmp_path)
    second = compose_base_cmd(["docker", "compose"], files, tmp_path)

    assert first == second


def test_the_podman_document_carries_the_proxy_beside_what_the_template_spells(
    tmp_path: Path,
) -> None:
    files = _repo(tmp_path, shared=_chain(*PROXY_ENV_NAMES))

    argv = compose_base_cmd(
        ["podman", "compose"], files, tmp_path, provider=ComposeProvider.PODMAN_COMPOSE
    )

    merged = tmp_path / MERGED_COMPOSE_FILENAME
    assert _f_entries(argv) == [str(merged)]
    text = merged.read_text(encoding="utf-8")
    assert "proxy.example.com" not in text
    services = yaml.safe_load(text)["services"]
    assert services["chat-bridge"]["environment"] == {"BRIDGE_PORT": "8080", **ALL_SIX}
    # A list-form block keeps its own entries; a bare name stays a passthrough.
    assert services["panel"]["environment"] == {"PANEL_MODE": "read", "TZ": None, **ALL_SIX}
    assert services["panel-redis"]["environment"] == ALL_SIX


def test_the_deployments_value_outranks_one_a_template_spells() -> None:
    """The override is the last word, as compose's own ``-f`` order makes it."""
    template = {"services": {"probe": {"environment": ["HTTPS_PROXY=http://other:1", "A=1"]}}}
    override = {"services": {"probe": {"environment": proxy_environment(["HTTPS_PROXY"])}}}

    merged = merge_compose_documents([template, override])

    assert merged["services"]["probe"]["environment"] == {
        "HTTPS_PROXY": "${HTTPS_PROXY:-}",
        "A": "1",
        "https_proxy": "${HTTPS_PROXY:-}",
    }
