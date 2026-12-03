"""The site proxy the env chain declares reaches every container OSPREY starts.

And every container reaches the deployment's own services directly: the bypass
list each is handed is the deployment's ``NO_PROXY`` plus the names OSPREY
itself knows, the same list whichever services an invocation names.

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
    labels_override_path,
    rendered_network_names,
    write_labels_override,
)
from osprey.deployment.compose_merge import MERGED_COMPOSE_FILENAME, merge_compose_documents
from osprey.deployment.proxy_env import (
    NETWORK_NAMES_KEY,
    PROXY_ENV_NAMES,
    compose_proxy_override,
    no_proxy_value,
    proxy_env_names_with_a_value,
    proxy_environment,
    service_network_names,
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
    entries = proxy_environment(PROXY_ENV_NAMES, no_proxy="localhost,127.0.0.1")

    assert entries == ALL_SIX
    assert list(entries) == list(ALL_SIX)


def test_a_proxy_with_no_value_is_written_under_neither_spelling() -> None:
    entries = proxy_environment(["HTTPS_PROXY", "NO_PROXY"], no_proxy="localhost,127.0.0.1")

    assert list(entries) == ["HTTPS_PROXY", "https_proxy", "NO_PROXY", "no_proxy"]
    assert proxy_environment([]) == {}


# ---------------------------------------------------------------------------
# The bypass list: the deployment's own, then the names OSPREY knows
# ---------------------------------------------------------------------------


def test_the_deployments_list_is_followed_by_loopback_and_the_render_names() -> None:
    value = no_proxy_value(".example.org,10.89.0.0/16", ["postgresql", "site-ariel-postgres"])

    assert value == "${NO_PROXY:-},localhost,127.0.0.1,postgresql,site-ariel-postgres"


def test_an_empty_base_leaves_no_separator_behind() -> None:
    value = no_proxy_value("", ["postgresql", "qmd-okf"])

    assert value == "localhost,127.0.0.1,postgresql,qmd-okf"
    assert no_proxy_value("  ") == "localhost,127.0.0.1"


def test_a_name_the_deployment_already_lists_is_not_repeated() -> None:
    value = no_proxy_value("LocalHost, postgresql ,idp.example.org", ["postgresql", "qmd-okf"])

    assert value == "${NO_PROXY:-},127.0.0.1,qmd-okf"
    assert no_proxy_value("localhost,127.0.0.1,qmd-okf", ["qmd-okf"]) == "${NO_PROXY:-}"


def test_a_render_name_is_added_once_and_in_render_order() -> None:
    value = no_proxy_value("", ["b-svc", "a-svc", "b-svc", "localhost"])

    assert value == "localhost,127.0.0.1,b-svc,a-svc"


def test_the_bypass_list_is_written_whenever_a_proxy_is_and_under_both_spellings() -> None:
    entries = proxy_environment(["HTTPS_PROXY"], network_names=["postgresql"])

    assert entries == {
        "HTTPS_PROXY": "${HTTPS_PROXY:-}",
        "https_proxy": "${HTTPS_PROXY:-}",
        "NO_PROXY": "localhost,127.0.0.1,postgresql",
        "no_proxy": "localhost,127.0.0.1,postgresql",
    }


def test_a_service_answers_to_its_key_its_container_name_and_its_aliases() -> None:
    services = {
        "postgresql": {
            "container_name": "site-ariel-postgres",
            "networks": {"osprey-network": {"aliases": ["ariel-postgres"]}},
        },
        "qmd-okf": {"container_name": "site-qmd-okf", "networks": ["osprey-network"]},
        "bare": None,
    }

    assert service_network_names(services) == [
        "postgresql",
        "site-ariel-postgres",
        "ariel-postgres",
        "qmd-okf",
        "site-qmd-okf",
        "bare",
    ]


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
        "NO_PROXY": "localhost,127.0.0.1",
        "no_proxy": "localhost,127.0.0.1",
    }


# ---------------------------------------------------------------------------
# The render names come from the whole render, whatever the invocation names
# ---------------------------------------------------------------------------

#: The bypass list of a deployment whose own list names one site domain.
SITE_CHAIN = f"HTTPS_PROXY={PROXY}\nNO_PROXY=.example.org\n"


def _rendered_site(tmp_path: Path) -> list[str]:
    """The two-file repo, with the labels override its render would have written."""
    files = _repo(tmp_path, shared=SITE_CHAIN)
    config = {"project_name": "site", "project_root": str(tmp_path)}
    write_labels_override(tmp_path / "build", files, config)
    return files


def _no_proxy_of(argv: list[str], service: str) -> dict[str, str]:
    document = yaml.safe_load(Path(_f_entries(argv)[-1]).read_text(encoding="utf-8"))
    environment = document["services"][service]["environment"]
    return {name: environment[name] for name in ("NO_PROXY", "no_proxy")}


def test_the_render_records_every_name_its_services_answer_to(tmp_path: Path) -> None:
    _rendered_site(tmp_path)

    assert rendered_network_names(tmp_path) == ["chat-bridge", "panel", "panel-redis"]
    override = yaml.safe_load(labels_override_path(tmp_path).read_text(encoding="utf-8"))
    assert override[NETWORK_NAMES_KEY] == ["chat-bridge", "panel", "panel-redis"]


def test_a_build_that_recorded_no_names_adds_loopback_alone(tmp_path: Path) -> None:
    files = _repo(tmp_path, shared=SITE_CHAIN)

    assert rendered_network_names(tmp_path) == []
    argv = compose_base_cmd(["docker", "compose"], files, tmp_path)
    assert _no_proxy_of(argv, "panel")["NO_PROXY"] == "${NO_PROXY:-},localhost,127.0.0.1"


def test_a_subset_invocation_writes_the_bypass_list_of_the_whole_render(tmp_path: Path) -> None:
    files = _rendered_site(tmp_path)
    expected = "${NO_PROXY:-},localhost,127.0.0.1,chat-bridge,panel,panel-redis"

    whole = compose_base_cmd(["docker", "compose"], files, tmp_path, env_file_args=[])
    subset = compose_base_cmd(["docker", "compose"], files[:1], tmp_path, env_file_args=[])
    reordered = compose_base_cmd(["docker", "compose"], files[::-1], tmp_path, env_file_args=[])

    assert _no_proxy_of(whole, "chat-bridge") == {"NO_PROXY": expected, "no_proxy": expected}
    assert _no_proxy_of(subset, "chat-bridge") == _no_proxy_of(whole, "chat-bridge")
    assert _no_proxy_of(reordered, "chat-bridge") == _no_proxy_of(whole, "chat-bridge")


def test_the_podman_document_carries_the_derived_bypass_list(tmp_path: Path) -> None:
    files = _rendered_site(tmp_path)
    expected = "${NO_PROXY:-},localhost,127.0.0.1,chat-bridge,panel,panel-redis"

    compose_base_cmd(
        ["podman", "compose"], files[:1], tmp_path, provider=ComposeProvider.PODMAN_COMPOSE
    )

    merged = yaml.safe_load((tmp_path / MERGED_COMPOSE_FILENAME).read_text(encoding="utf-8"))
    assert list(merged["services"]) == ["chat-bridge"]
    environment = merged["services"]["chat-bridge"]["environment"]
    assert environment["NO_PROXY"] == expected
    assert environment["no_proxy"] == expected
    # The record of names is the render's, not a compose key of the invocation.
    assert NETWORK_NAMES_KEY not in merged


def test_every_shipped_template_dials_only_names_the_render_records() -> None:
    """Each shipped service is recorded under its key and its container name,
    and the two in-network aliases the store templates pin are recorded too."""
    names: list[str] = []
    for golden in sorted(RENDER_DEFAULTS.glob("*.yml")):
        services = yaml.safe_load(golden.read_text(encoding="utf-8")).get("services") or {}
        for key, service in services.items():
            recorded = service_network_names({key: service})
            assert recorded[0] == key
            if service.get("container_name"):
                assert service["container_name"] in recorded
            names.extend(recorded)

    assert {"ariel-postgres", "archiver-mongodb"} <= set(names)
